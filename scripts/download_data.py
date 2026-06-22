"""下载并规范化 NER 数据集(CoNLL-2003 英文 + MSRA 中文)。

HF 上同一数据集有多个镜像/版本、字段命名不一,这里按优先级尝试多个 ID,
成功后统一导出为 JSONL:每行 {"tokens": [...], "tags": ["B-PER", ...]}(BIO 字符串标签)。

用法:
    source scripts/env.sh   # 设置 HF_ENDPOINT=hf-mirror, 清代理
    python scripts/download_data.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# 每个数据集按优先级尝试的 (hf_id, config) 列表;datasets>=3 不再支持脚本式加载,
# 故优先选 parquet/标准格式的社区镜像。
CANDIDATES = {
    "conll2003": [
        ("eriktks/conll2003", None),
        ("tomaarsen/conll2003", None),
        ("DFKI-SLT/conll2003", None),
        ("conll2003", None),
    ],
    "msra": [
        ("doushabao4766/msra_ner_k_V3", None),
        ("Rosenberg/msra-ner", None),
        ("msra_ner", None),
    ],
}

# 不同数据集里标签列的可能命名
TAG_KEYS = ["ner_tags", "tags", "labels", "ner"]
TOKEN_KEYS = ["tokens", "words", "text"]


def _find_key(features, candidates):
    for k in candidates:
        if k in features:
            return k
    return None


def _resolve_label_names(feat):
    """从某列的 feature 中取出 BIO 标签名表(若是 ClassLabel 序列)。"""
    try:
        inner = feat.feature  # Sequence(...).feature
        if hasattr(inner, "names"):
            return inner.names
    except Exception:
        pass
    return None


def export_split(ds, token_key, tag_key, label_names, out_path: Path):
    n = 0
    with out_path.open("w", encoding="utf-8") as f:
        for ex in ds:
            tokens = ex[token_key]
            raw_tags = ex[tag_key]
            if label_names is not None and len(raw_tags) and isinstance(raw_tags[0], int):
                tags = [label_names[t] for t in raw_tags]
            else:
                tags = [str(t) for t in raw_tags]
            f.write(json.dumps({"tokens": tokens, "tags": tags}, ensure_ascii=False) + "\n")
            n += 1
    return n


def try_load(name: str, candidates):
    from datasets import load_dataset

    for hf_id, config in candidates:
        try:
            print(f"[{name}] 尝试 {hf_id} (config={config}) ...", flush=True)
            ds = load_dataset(hf_id, config) if config else load_dataset(hf_id)
            print(f"[{name}] 成功:{hf_id}  splits={list(ds.keys())}", flush=True)
            return hf_id, ds
        except Exception as e:
            print(f"[{name}]   失败:{type(e).__name__}: {str(e)[:160]}", flush=True)
    return None, None


def process(name: str):
    hf_id, ds = try_load(name, CANDIDATES[name])
    if ds is None:
        print(f"[{name}] !! 所有候选都失败,需手动处理", flush=True)
        return False

    out_dir = DATA_DIR / name
    out_dir.mkdir(parents=True, exist_ok=True)

    # 取任一 split 解析字段名 + 标签表
    sample_split = next(iter(ds.values()))
    features = sample_split.features
    token_key = _find_key(features, TOKEN_KEYS)
    tag_key = _find_key(features, TAG_KEYS)
    if token_key is None or tag_key is None:
        print(f"[{name}] !! 无法识别字段,features={list(features.keys())}", flush=True)
        return False
    label_names = _resolve_label_names(features[tag_key])
    print(f"[{name}] token_key={token_key} tag_key={tag_key} "
          f"labels={label_names if label_names else '(字符串标签)'}", flush=True)

    for split_name, split_ds in ds.items():
        # 规范化 split 名:train/validation/test
        norm = {"valid": "validation", "dev": "validation"}.get(split_name, split_name)
        out_path = out_dir / f"{norm}.jsonl"
        n = export_split(split_ds, token_key, tag_key, label_names, out_path)
        print(f"[{name}]   {split_name} -> {out_path.name}: {n} 句", flush=True)

    # 记录元信息
    meta = {"hf_id": hf_id, "token_key": token_key, "tag_key": tag_key,
            "label_names": label_names, "splits": list(ds.keys())}
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))
    print(f"[{name}] 完成 -> {out_dir}", flush=True)
    return True


def main():
    if "HF_ENDPOINT" not in os.environ:
        print("提示:未检测到 HF_ENDPOINT,建议先 `source scripts/env.sh` 使用 hf-mirror", flush=True)
    targets = sys.argv[1:] or ["conll2003", "msra"]
    ok = {}
    for name in targets:
        ok[name] = process(name)
        print("-" * 60, flush=True)
    print("结果:", ok)
    if not all(ok.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
