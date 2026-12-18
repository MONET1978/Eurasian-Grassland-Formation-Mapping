"""test1217 单次实验入口。

用法：
    python test1217/run_test1217.py --config test1217/configs/<name>.json
    python test1217/run_test1217.py --config ... --smoke --epochs 3

所有输出写入 test1217/results/<name>（或配置中的 out_dir），不触碰现有 results/。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

TEST_DIR = Path(__file__).resolve().parent
if str(TEST_DIR) not in sys.path:
    sys.path.insert(0, str(TEST_DIR))

from test_core import TestConfig, run_experiment  # noqa: E402


def load_config(path: Path) -> TestConfig:
    raw = json.loads(path.read_text(encoding="utf-8"))
    # JSON 数组还原为 dataclass 期望的 tuple
    for key in ("hidden_units", "seeds", "prior_taus", "drop_features"):
        if key in raw and isinstance(raw[key], list):
            raw[key] = tuple(raw[key])
    return TestConfig(**raw)


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="test1217 单次实验")
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--name", default=None, help="覆盖配置中的实验名")
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--smoke", action="store_true", help="冒烟：每类最多 12 样本 + 短训练")
    p.add_argument("--save-models", action="store_true")
    p.add_argument("--device", default=None)
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    cfg = load_config(args.config)
    if args.name:
        cfg.name = args.name
    if args.out_dir:
        cfg.out_dir = str(args.out_dir)
    if args.epochs is not None:
        cfg.epochs = args.epochs
    if args.smoke:
        cfg.smoke = True
        if args.epochs is None:
            cfg.epochs = 3
        cfg.bootstrap = min(cfg.bootstrap, 50)
    if args.save_models:
        cfg.save_models = True
    if args.device:
        cfg.device = args.device
    result = run_experiment(cfg)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
