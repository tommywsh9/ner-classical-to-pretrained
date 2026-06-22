"""批量运行全部实验,并把每个配置落盘到 configs/ 以便复现。

实验矩阵(13 个):
  CoNLL-2003: hmm, crf_feature, bilstm, bilstm_crf, bilstm_crf(-char), bert, bert_crf
  MSRA(字级,use_char=False): hmm, crf_feature, bilstm, bilstm_crf, bert, bert_crf

用法:
  python scripts/run_all.py                       # 全部(cuda:0)
  python scripts/run_all.py --dataset conll2003 --device cuda:0   # 仅英文
  python scripts/run_all.py --dataset msra --device cuda:1        # 仅中文(可与上者并行)
  python scripts/run_all.py --only bilstm_crf_conll               # 单个
  python scripts/run_all.py --skip-existing                       # 跳过已有结果
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.ner.train import run  # noqa: E402

CONFIGS_DIR = ROOT / "configs"
RESULTS_DIR = ROOT / "results"


def conll(model, name=None, **kw):
    c = {"name": name or f"{model}_conll", "dataset": "conll2003", "model": model,
         "seed": 42}
    c.update(kw)
    return c


def msra(model, name=None, **kw):
    c = {"name": name or f"{model}_msra", "dataset": "msra", "model": model, "seed": 42}
    c.update(kw)
    return c


EXPERIMENTS = [
    # ---------- CoNLL-2003(词级,char-CNN 开) ----------
    conll("hmm"),
    conll("crf_feature"),
    conll("bilstm", epochs=30, use_char=True),
    conll("bilstm_crf", epochs=30, use_char=True),
    conll("bilstm_crf", name="bilstm_crf_nochar_conll", epochs=30, use_char=False),
    conll("bilstm_crf", name="bilstm_crf_glove_conll", epochs=30, use_char=True,
          pretrained="glove"),
    conll("bert", model_name="bert-base-cased", epochs=4, batch_size=32),
    conll("bert_crf", model_name="bert-base-cased", epochs=4, batch_size=32),
    # ---------- MSRA(字级,use_char=False) ----------
    msra("hmm"),
    msra("crf_feature"),
    msra("bilstm", epochs=20, use_char=False),
    msra("bilstm_crf", epochs=20, use_char=False),
    msra("bert", model_name="bert-base-chinese", epochs=4, batch_size=32),
    msra("bert_crf", model_name="bert-base-chinese", epochs=4, batch_size=32),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["conll2003", "msra"], default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--only", default=None)
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()

    CONFIGS_DIR.mkdir(exist_ok=True)
    exps = EXPERIMENTS
    if args.dataset:
        exps = [e for e in exps if e["dataset"] == args.dataset]
    if args.only:
        exps = [e for e in exps if e["name"] == args.only]

    print(f"将运行 {len(exps)} 个实验:{[e['name'] for e in exps]}", flush=True)
    for cfg in exps:
        if args.device:
            cfg["device"] = args.device
        # 落盘配置
        (CONFIGS_DIR / f"{cfg['name']}.yaml").write_text(
            yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False))
        if args.skip_existing and (RESULTS_DIR / f"{cfg['name']}.json").exists():
            print(f"跳过(已存在):{cfg['name']}", flush=True)
            continue
        print("=" * 70, flush=True)
        try:
            run(cfg)
        except Exception as e:
            import traceback
            print(f"!! 实验 {cfg['name']} 失败:{e}", flush=True)
            traceback.print_exc()


if __name__ == "__main__":
    main()
