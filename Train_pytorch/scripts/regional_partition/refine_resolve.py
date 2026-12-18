"""共享双任务 MLP + 分区残差条件化（RESOLVE 分区信息以残差方式注入）。

迁移自 Eurasia_SamplesData/1217_分区训练实验/scripts/refine_multitask_mps.py。
模型结构、损失权重、正则与选优规则保持不变，只改动导入路径与设备选择。

核心思路：
  1. 一个共享主干（128 维）同时输出 Alliance 头与 Formation 头，两个头的损失按 0.35 加权；
  2. 分区信息不做输入特征拼接，而是作为一维嵌入加到共享表示上：
     z = z + 0.35 * Residual(zone_onehot)，训练时 zone 以 0.40 概率被置零（分区 dropout），
     使模型在缺少分区时退化到统一模型的表达能力；
  3. 残差层权重零初始化，训练起点与原统一模型完全等价；
  4. 推理时用 a + power * b[:, parent] 把 Formation 先验并入 Alliance 对数概率，
     power 在 {0, 0.25, 0.5} 上按验证集 MacroF1 + 0.35*OA 选择。

产物（results/1217_regional_partition/refinement/<tag>_merged315_<protocol>/）：
  unified/、regional/ 两个分支的权重与验证曲线，predictions.csv，
  comparison.json（与 1217 原配对结果同口径），metrics.csv 与空间块 bootstrap。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "hierarchical_mlp"))
sys.path.insert(0, str(HERE))

from hierarchy_core import AllianceDNN, make_batches, set_seed  # noqa: E402
from train_paired import RESULTS, TABLES, dump, get_metrics, score  # noqa: E402

DEV = torch.device("mps")


class JointMLP(nn.Module):
    def __init__(self, bands, nclasses, nforms, conditioned):
        super().__init__()
        self.shared = AllianceDNN(bands, 128, (512, 256), .20).net
        self.head = nn.Sequential(nn.LayerNorm(128), nn.GELU(), nn.Dropout(.12))
        self.alliance = nn.Linear(128, nclasses)
        self.formation = nn.Linear(128, nforms)
        self.residual = nn.Linear(5, 128, bias=False) if conditioned else None
        if self.residual is not None:
            nn.init.zeros_(self.residual.weight)

    def forward(self, x, zone):
        z = self.shared(x)
        if self.residual is not None:
            if self.training:
                zone = nn.functional.dropout(zone, .40, training=True)
            z = z + .35 * self.residual(zone)
        z = self.head(z)
        return self.alliance(z), self.formation(z)


@torch.no_grad()
def probabilities(model, x, zone):
    model.eval()
    aa, ff = [], []
    for k in range(0, len(x), 2048):
        a, f = model(torch.as_tensor(x[k:k + 2048], device=DEV),
                     torch.as_tensor(zone[k:k + 2048], device=DEV))
        aa.append(a.log_softmax(dim=1).cpu().numpy())
        ff.append(f.log_softmax(dim=1).cpu().numpy())
    return np.concatenate(aa), np.concatenate(ff)


def train(x, zone, y, f, parents, tr, va, labels, folder, with_zone, epochs, seed):
    folder.mkdir(parents=True)
    set_seed(seed)
    model = JointMLP(x.shape[1], len(labels), len(np.unique(f[tr])), with_zone).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=.0012, weight_decay=.003)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=.0001)
    counts = np.bincount(y[tr], minlength=len(labels))
    weights = np.power(np.median(counts) / counts, .25)
    loss = nn.CrossEntropyLoss(weight=torch.as_tensor(weights, dtype=torch.float32, device=DEV))
    F_loss = nn.CrossEntropyLoss()
    tx, tz, ta, tf = (torch.as_tensor(v[tr], device=DEV) for v in [x, zone, y, f])
    rng = np.random.default_rng(seed)
    history = []
    best = (-1., -1.)
    for e in range(epochs):
        model.train()
        for batch in make_batches(len(tr), 256, rng):
            i = torch.as_tensor(batch, dtype=torch.long, device=DEV)
            a, b = model(tx[i], tz[i])
            err = loss(a, ta[i]) + .35 * F_loss(b, tf[i])
            opt.zero_grad(set_to_none=True)
            err.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            opt.step()
        schedule.step()
        a, b = probabilities(model, x[va], zone[va])
        for power in (0., .25, .5):
            yp = (a + power * b[:, parents]).argmax(axis=1)
            m = get_metrics(y[va], yp, np.unique(y[va]))
            history.append({"epoch": e + 1, "power": power, **m})
            # 固定效用函数：在类别覆盖与正确点数之间取平衡。
            utility = (m["MacroF1"] + .35 * m["OA"], m["OA"])
            if utility > best:
                best = utility
                info = {"epoch": e + 1, "power": power, **m}
                torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()},
                           folder / "model.pt")
        if e == 0 or (e + 1) % 10 == 0:
            print(folder.name, e + 1, info, flush=True)
    dump(folder / "validation.json", {"selected": info, "history": history,
                                      "conditioned": with_zone, "seed": seed})
    model.load_state_dict(torch.load(folder / "model.pt", map_location="cpu", weights_only=True))
    return model, info


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("protocol", choices=["block", "east_holdout"])
    ap.add_argument("--epochs", type=int, default=65)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--device", choices=["mps", "cpu", "cuda"], default="mps")
    args = ap.parse_args()
    global DEV
    if args.device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS unavailable; pass --device cpu to use CPU")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; pass --device cpu to use CPU")
    DEV = torch.device(args.device)
    torch.set_num_threads(2)
    case = f"merged315_{args.protocol}"
    out = RESULTS / "refinement" / f"{args.tag}_{case}"
    out.mkdir(parents=True)
    d = pd.read_csv(TABLES / f"{case}_assignments.csv")
    cols = json.loads((TABLES / "merged315_features.json").read_text())
    feats = pd.read_csv(TABLES / "merged315_features.csv.gz", usecols=["Index", *cols])
    d = d.merge(feats, validate="one_to_one")
    tr, va, te = [np.flatnonzero(d.split.eq(k) & (d.class_supported if k != "test" else True))
                  for k in ["train", "val", "test"]]
    raw = d[cols].to_numpy(dtype="float32", copy=True)
    raw[~np.isfinite(raw)] = np.nan
    im = SimpleImputer(strategy="median", keep_empty_features=True).fit(raw[tr])
    scaler = StandardScaler().fit(im.transform(raw[tr]))
    x = np.clip(scaler.transform(im.transform(raw)), -8, 8).astype("float32")
    zone = (d.zone.to_numpy()[:, None] == np.arange(5)).astype("float32")
    labs = np.unique(d.num.iloc[tr])
    forms = np.unique(d.Formation.iloc[tr])
    y = np.searchsorted(labs, d.num)
    f = np.searchsorted(forms, d.Formation)
    parent = d[["num", "Formation"]].drop_duplicates().set_index("num").Formation.reindex(labs)
    parents = np.searchsorted(forms, parent)
    assert len(np.unique(f[tr])) == len(forms)
    np.savez(out / "preprocessing.npz", median=im.statistics_, mean=scaler.mean_,
             scale=scaler.scale_, alliance=labs, formation=forms.astype(str),
             alliance_parent=parents)
    dump(out / "config.json", {"args": vars(args), "device": args.device,
                               "feature_count": len(cols), "feature_order": cols,
                               "torch": torch.__version__, "seed": 42, "batch_size": 256,
                               "steps": [512, 256, 128], "formation_weight": .35,
                               "selection_utility": "MacroF1 + 0.35*OA", "z_score_clip": 8,
                               "regional_residual_scale": .35, "regional_dropout": .4,
                               "alliance_class_weight_power": .25, "optimizer": "AdamW",
                               "learning_rate": .0012, "weight_decay": .003})
    both = []
    for n, cond in [("unified", False), ("regional", True)]:
        both.append(train(x, zone, y, f, parents, tr, va, labs, out / n, cond, args.epochs, 42))
    dump(out / "validation_selection.json", {"selected_unified": "multitask_unified",
                                             "selected_resolve": "multitask_regional",
                                             "candidate_metrics": {
                                                 k: info for k, (_, info) in
                                                 zip(["multitask_unified", "multitask_regional"], both)}})
    old = pd.read_csv(RESULTS / f"pilot_{case}" / "predictions.csv")
    q = d.iloc[te][["Index", "num", "Formation", "zone", "col", "row", "source",
                    "class_supported"]].copy()
    np.testing.assert_array_equal(q.Index, old.Index)
    for name, (model, info) in zip(["unified", "regional"], both):
        a, b = probabilities(model, x[te], zone[te])
        yp = (a + info["power"] * b[:, parents]).argmax(axis=1)
        q[f"{name}_Formation"] = forms[parents[yp]]
        q[f"{name}_num"] = labs[yp]
    q["previous_unified_num"] = old.unified_num.to_numpy()
    q["previous_regional_num"] = old.regional_num.to_numpy()
    q["matched_flat_unified_num"] = q.unified_num
    q["matched_flat_resolve_num"] = q.regional_num
    q.to_csv(out / "predictions.csv", index=False)
    score(q, out)
    compare = {}
    for kind, t in [("all_test", q), ("supported", q[q.class_supported])]:
        compare[kind] = {k: get_metrics(t.num.to_numpy(), t[f"{k}_num"].to_numpy(), np.unique(t.num))
                         for k in ["unified", "regional", "previous_unified", "previous_regional"]}
    dump(out / "comparison.json", compare)
    print("COMPLETE", out, compare, flush=True)


if __name__ == "__main__":
    main()
