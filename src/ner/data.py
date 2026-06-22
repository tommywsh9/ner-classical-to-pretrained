"""数据加载与编码,全项目共用。

提供两层接口:
  1) 原始接口(HMM / 特征 CRF 用):read_dataset 返回 {split: [{"tokens","tags"}]}。
  2) 张量接口(BiLSTM-CRF / BERT 用):Vocab / 标签映射 / TorchNERDataset / collate。

数据由 scripts/download_data.py 规范化为 data/<name>/<split>.jsonl。
MSRA 无 validation,这里用固定随机种子从 train 切出一份 dev。
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import torch

DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data"
PAD, UNK = "<pad>", "<unk>"


# ----------------------------- 原始加载 ----------------------------- #
def load_jsonl(path: Path) -> List[Dict]:
    out = []
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            out.append(json.loads(line))
    return out


def read_dataset(name: str, dev_ratio: float = 0.1, seed: int = 42) -> Dict[str, List[Dict]]:
    """返回 {'train','validation','test': [{'tokens','tags'}]}。MSRA 无 dev 则从 train 切。"""
    d = DATA_DIR / name
    splits = {}
    for split in ["train", "validation", "test"]:
        p = d / f"{split}.jsonl"
        if p.exists():
            # 过滤空句(0 token):MSRA 训练/测试各含 1 句,会使 pack_padded_sequence
            # 报错且无任何实体信号,属标准预处理。
            splits[split] = [e for e in load_jsonl(p) if len(e["tokens"]) > 0]
    if "validation" not in splits:
        train = splits["train"]
        idx = list(range(len(train)))
        random.Random(seed).shuffle(idx)
        n_dev = int(len(train) * dev_ratio)
        dev_idx = set(idx[:n_dev])
        splits["validation"] = [train[i] for i in sorted(dev_idx)]
        splits["train"] = [train[i] for i in idx[n_dev:]]
    return splits


def build_label_list(train: List[Dict]) -> List[str]:
    """标签表,'O' 固定放 0 号,其余按字母序。"""
    labels = sorted({t for ex in train for t in ex["tags"]})
    if "O" in labels:
        labels.remove("O")
    return ["O"] + labels


# ----------------------------- 词表 ----------------------------- #
@dataclass
class Vocab:
    itos: List[str]

    def __post_init__(self):
        self.stoi = {s: i for i, s in enumerate(self.itos)}

    def __len__(self):
        return len(self.itos)

    def encode(self, tokens: List[str]) -> List[int]:
        unk = self.stoi[UNK]
        return [self.stoi.get(t, unk) for t in tokens]

    @classmethod
    def build(cls, examples: List[Dict], min_freq: int = 1, lowercase: bool = False) -> "Vocab":
        from collections import Counter
        c = Counter()
        for ex in examples:
            for w in ex["tokens"]:
                c[w.lower() if lowercase else w] += 1
        itos = [PAD, UNK] + sorted([w for w, n in c.items() if n >= min_freq])
        return cls(itos)

    @classmethod
    def build_chars(cls, examples: List[Dict]) -> "Vocab":
        chars = set()
        for ex in examples:
            for w in ex["tokens"]:
                chars.update(w)
        return cls([PAD, UNK] + sorted(chars))


def load_glove(path, vocab: "Vocab", dim: int):
    """构建与 vocab 对齐的 GloVe 嵌入矩阵;未命中词随机初始化。返回 (matrix, n_found)。
    GloVe 词表为小写,故 vocab 需以 lowercase=True 构建。"""
    matrix = torch.empty(len(vocab), dim).uniform_(-0.1, 0.1)
    matrix[vocab.stoi[PAD]].zero_()
    found = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip().split(" ")
            w = parts[0]
            i = vocab.stoi.get(w)
            if i is not None and len(parts) == dim + 1:
                matrix[i] = torch.tensor([float(x) for x in parts[1:]])
                found += 1
    return matrix, found


# ----------------------------- 张量数据集 ----------------------------- #
class TorchNERDataset(torch.utils.data.Dataset):
    def __init__(self, examples, word_vocab, char_vocab, label2id,
                 lowercase=False, max_word_len=20):
        self.examples = examples
        self.wv = word_vocab
        self.cv = char_vocab
        self.label2id = label2id
        self.lowercase = lowercase
        self.max_word_len = max_word_len

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, i):
        ex = self.examples[i]
        toks = ex["tokens"]
        words = [w.lower() for w in toks] if self.lowercase else toks
        word_ids = self.wv.encode(words)
        char_ids = [
            [self.cv.stoi.get(ch, self.cv.stoi[UNK]) for ch in w[: self.max_word_len]]
            for w in toks
        ]
        tag_ids = [self.label2id[t] for t in ex["tags"]]
        return {"word_ids": word_ids, "char_ids": char_ids, "tag_ids": tag_ids,
                "length": len(toks)}


def make_collate(pad_word=0, pad_char=0, pad_tag=0):
    def collate(batch):
        B = len(batch)
        max_len = max(b["length"] for b in batch)
        max_wl = max((len(c) for b in batch for c in b["char_ids"]), default=1)
        max_wl = max(max_wl, 1)
        word = torch.full((B, max_len), pad_word, dtype=torch.long)
        char = torch.full((B, max_len, max_wl), pad_char, dtype=torch.long)
        tag = torch.full((B, max_len), pad_tag, dtype=torch.long)
        mask = torch.zeros((B, max_len), dtype=torch.bool)
        lengths = torch.tensor([b["length"] for b in batch], dtype=torch.long)
        for i, b in enumerate(batch):
            L = b["length"]
            word[i, :L] = torch.tensor(b["word_ids"])
            tag[i, :L] = torch.tensor(b["tag_ids"])
            mask[i, :L] = True
            for j, c in enumerate(b["char_ids"]):
                if c:
                    char[i, j, : len(c)] = torch.tensor(c)
        return {"word": word, "char": char, "tag": tag, "mask": mask, "lengths": lengths}
    return collate


if __name__ == "__main__":
    for name in ["conll2003", "msra"]:
        ds = read_dataset(name)
        labels = build_label_list(ds["train"])
        label2id = {l: i for i, l in enumerate(labels)}
        wv = Vocab.build(ds["train"], min_freq=1, lowercase=(name == "conll2003"))
        cv = Vocab.build_chars(ds["train"])
        print(f"=== {name} ===")
        print(f"  splits: " + ", ".join(f"{k}={len(v)}" for k, v in ds.items()))
        print(f"  labels({len(labels)}): {labels}")
        print(f"  word vocab={len(wv)}  char vocab={len(cv)}")
        torch_ds = TorchNERDataset(ds["train"], wv, cv, label2id,
                                   lowercase=(name == "conll2003"))
        loader = torch.utils.data.DataLoader(torch_ds, batch_size=4,
                                             collate_fn=make_collate())
        batch = next(iter(loader))
        print("  batch shapes:", {k: tuple(v.shape) for k, v in batch.items()})
    print("data.py self-test passed.")
