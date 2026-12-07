#------plot_tf_vs_pytorch.py------
# 生成 TensorFlow 与 PyTorch 精度对比图：
#   (a) 两级精度汇总（Formation / Alliance 的 OA 与 Macro-F1），OA 带 Wilson 95% CI
#   (b) Formation 级分类别 F1（PyTorch 分层 / PyTorch 空间分块 / TensorFlow 同一测试集）
# 数据来源：results1202（PyTorch）与 results_tf1202（TensorFlow）
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
PROJECT_ROOT = BASE.parents[3]
PT_DIR = PROJECT_ROOT / "results" / "20261202_dnn_pytorch"
TF_DIR = PROJECT_ROOT / "results" / "20261202_dnn_tensorflow"
OUT = TF_DIR / "fig_tf_vs_pytorch.png"

# 中文字体（macOS 自带）
plt.rcParams["font.family"] = ["Songti SC", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

FORMATION_EN = {
    "丛生草类草原": "Tussok Steppe",
    "丛生草类草甸": "Tussok Meadow",
    "农业植被": "Agricultural Veg.",
    "半乔木与灌木荒漠": "Semi-Arbor/Shrub Desert",
    "半灌木与草本荒漠": "Semi-Shrub/Herb Desert",
    "半灌木草原": "Semi-Shrub Steppe",
    "杂类草草原": "Forb Grassland",
    "根茎草类草甸": "Rhizome Meadow",
    "裸地": "Barren",
}
SHORT = {
    "丛生草类草原": "Tussok Steppe",
    "丛生草类草甸": "Tussok Meadow",
    "农业植被": "Agric. Veg.",
    "半乔木与灌木荒漠": "Semi-Arbor/Shrub Des.",
    "半灌木与草本荒漠": "Semi-Shrub/Herb Des.",
    "半灌木草原": "Semi-Shrub Steppe",
    "杂类草草原": "Forb Grassland",
    "根茎草类草甸": "Rhizome Meadow",
    "裸地": "Barren",
}


def wilson_ci(acc, n, z=1.96):
    denom = 1 + z * z / n
    center = (acc + z * z / (2 * n)) / denom
    half = z * np.sqrt(acc * (1 - acc) / n + z * z / (4 * n * n)) / denom
    return center - half, center + half


def parse_formation_f1(path, header):
    """从 classification_report 文本中提取 Formation 各类的 F1 与 support。"""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    start = next(i for i, line in enumerate(lines) if header in line)
    out = {}
    for line in lines[start + 1:]:
        if "accuracy" in line:
            break
        m = re.match(r"^\s*(.+?)\s{2,}([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+(\d+)\s*$", line)
        if not m:
            continue
        name = m.group(1).strip()
        if name in {"precision", "macro avg", "weighted avg"}:
            continue
        out[name] = (float(m.group(4)), int(m.group(5)))
    return out


def main():
    pt = pd.read_csv(PT_DIR / "metrics_summary.csv", encoding="utf-8-sig")
    tf = pd.read_csv(TF_DIR / "metrics_tf.csv", encoding="utf-8-sig")

    def pt_get(mode, model):
        r = pt[(pt["mode"] == mode) & (pt["model"] == model) & (pt["split"] == "test")].iloc[0]
        return {"OA": float(r["accuracy"]), "macro_f1": float(r["macro_f1"]), "n": int(r["n"])}

    def tf_get(level):
        if level == "Formation":
            r = tf[(tf["level"] == "Formation") & (tf["model"] == "Formation")
                   & (tf["split"] == "test")].iloc[0]
        else:
            r = tf[(tf["level"] == "Alliance")
                   & (tf["model"] == "HierarchicalEndToEnd")].iloc[0]
        return {"OA": float(r["accuracy"]), "macro_f1": float(r["macro_f1"]),
                "n": int(r["n"]), "oa_ci_low": float(r["oa_ci_low"]),
                "oa_ci_high": float(r["oa_ci_high"])}

    series = [
        ("PyTorch 分层随机测试集", "#4C72B0", pt_get("stratified", "Formation"),
         pt_get("stratified", "HierarchicalEndToEnd")),
        ("PyTorch 空间分块测试集", "#DD8452", pt_get("spatial", "Formation"),
         pt_get("spatial", "HierarchicalEndToEnd")),
        ("TensorFlow 同一测试集", "#55A868", tf_get("Formation"), tf_get("Alliance")),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(17.5, 7.2),
                                   gridspec_kw={"width_ratios": [1.0, 1.45]})

    # ---------- (a) 汇总指标 ----------
    metric_keys = [("Formation", "OA", "Formation\nOA"),
                   ("Formation", "macro_f1", "Formation\nMacro-F1"),
                   ("Alliance", "OA", "Alliance\nOA"),
                   ("Alliance", "macro_f1", "Alliance\nMacro-F1")]
    x = np.arange(len(metric_keys))
    width = 0.8 / len(series)
    for j, (label, color, f_res, a_res) in enumerate(series):
        vals, errs = [], []
        for level, key, _ in metric_keys:
            res = f_res if level == "Formation" else a_res
            vals.append(res[key])
            if key == "OA":
                lo, hi = (res["oa_ci_low"], res["oa_ci_high"]) if "oa_ci_low" in res \
                    else wilson_ci(res["OA"], res["n"])
                errs.append([res[key] - lo, hi - res[key]])
            else:
                errs.append([0.0, 0.0])
        errs = np.array(errs).T
        bars = ax1.bar(x + (j - (len(series) - 1) / 2) * width, vals, width,
                       label=label, color=color, edgecolor="black", linewidth=0.5)
        if errs.max() > 0:
            ax1.errorbar(x + (j - (len(series) - 1) / 2) * width, vals,
                         yerr=errs, fmt="none", ecolor="black", elinewidth=0.9, capsize=2.5)
        for b, v in zip(bars, vals):
            ax1.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f}",
                     ha="center", va="bottom", fontsize=7.5)

    ax1.set_xticks(x)
    ax1.set_xticklabels([t for _, _, t in metric_keys], fontsize=10)
    ax1.set_ylim(0, 0.75)
    ax1.set_ylabel("Accuracy / F1", fontsize=11)
    ax1.set_title("(a) 两级总体精度对比（误差棒为 Wilson 95% CI）",
                  fontsize=12, fontweight="bold")
    ax1.grid(axis="y", alpha=0.3)
    ax1.legend(fontsize=8.5, loc="upper right")
    ax1.text(0.01, 0.97,
             "Formation: 9 类；Alliance: 32 类（层次式端到端）\n"
             "PyTorch test n=279/285；TensorFlow test n=279",
             transform=ax1.transAxes, fontsize=7.5, va="top", color="#444444")

    # ---------- (b) 分类别 F1 ----------
    f1_pt = parse_formation_f1(PT_DIR / "reports_stratified.txt", "[stratified] Formation 测试集")
    f1_pt_sp = parse_formation_f1(PT_DIR / "reports_spatial.txt", "[spatial] Formation 测试集")
    f1_tf = parse_formation_f1(TF_DIR / "reports_tf.txt", "[TF] Formation test")

    order = [k for k in FORMATION_EN if k in f1_tf]
    order.sort(key=lambda k: -f1_tf[k][0])
    xs = np.arange(len(order))
    w = 0.8 / 3
    for j, (vals_src, label, color, hatch) in enumerate([
            (f1_pt, "PyTorch 分层随机", "#4C72B0", None),
            (f1_pt_sp, "PyTorch 空间分块", "#DD8452", "//"),
            (f1_tf, "TensorFlow 同一测试集", "#55A868", None)]):
        vals = [vals_src.get(k, (np.nan, 0))[0] for k in order]
        bars = ax2.bar(xs + (j - 1) * w, vals, w, label=label, color=color,
                       edgecolor="black", linewidth=0.4, hatch=hatch)
        for b, v in zip(bars, vals):
            if np.isfinite(v):
                ax2.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.2f}",
                         ha="center", va="bottom", fontsize=6.6, rotation=0)

    ax2.set_xticks(xs)
    ax2.set_xticklabels([SHORT.get(k, FORMATION_EN.get(k, k)) for k in order],
                        fontsize=8.5, rotation=20, ha="right")
    ax2.set_ylim(0, 0.95)
    ax2.set_ylabel("F1-score", fontsize=11)
    ax2.set_title("(b) Formation 级分类别 F1", fontsize=12, fontweight="bold")
    ax2.grid(axis="y", alpha=0.3)
    ax2.legend(fontsize=8.5, loc="upper right")

    fig.suptitle("TensorFlow vs PyTorch：4 层 DNN 草地群系制图精度对比",
                 fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(OUT, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"对比图已保存: {OUT}")

    for label, _, f_res, a_res in series:
        print(f"{label}: Formation OA={f_res['OA']:.4f} F1={f_res['macro_f1']:.4f} | "
              f"Alliance OA={a_res['OA']:.4f} F1={a_res['macro_f1']:.4f}")


if __name__ == "__main__":
    main()
