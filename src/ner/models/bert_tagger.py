"""BERT / BERT-CRF 序列标注(HuggingFace 微调)。

子词对齐:每个原始词(或中文字)取其首个 subword 的隐状态作为该词表示,
gather 成词级发射 [B, n_words, T],再过 softmax(交叉熵)或 CRF。
use_crf 开关复用同一套词级发射。
"""
from __future__ import annotations

from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from .crf import CRF


# ----------------------------- 编码 ----------------------------- #
def encode_example(tokens: List[str], tags: List[str], tokenizer, label2id,
                   max_length: int = 256) -> Dict:
    enc = tokenizer(tokens, is_split_into_words=True, truncation=True,
                    max_length=max_length)
    word_ids = enc.word_ids()
    first_pos, word_labels = [], []
    seen = set()
    for pos, wid in enumerate(word_ids):
        if wid is None or wid in seen:
            continue
        seen.add(wid)
        first_pos.append(pos)
        word_labels.append(label2id[tags[wid]])
    return {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"],
            "first_pos": first_pos, "word_labels": word_labels}


def make_bert_collate(pad_id: int):
    def collate(batch):
        B = len(batch)
        max_sub = max(len(b["input_ids"]) for b in batch)
        max_w = max(len(b["first_pos"]) for b in batch)
        input_ids = torch.full((B, max_sub), pad_id, dtype=torch.long)
        attn = torch.zeros((B, max_sub), dtype=torch.long)
        word_index = torch.zeros((B, max_w), dtype=torch.long)
        word_labels = torch.zeros((B, max_w), dtype=torch.long)
        word_mask = torch.zeros((B, max_w), dtype=torch.bool)
        for i, b in enumerate(batch):
            s = len(b["input_ids"])
            input_ids[i, :s] = torch.tensor(b["input_ids"])
            attn[i, :s] = torch.tensor(b["attention_mask"])
            w = len(b["first_pos"])
            word_index[i, :w] = torch.tensor(b["first_pos"])
            word_labels[i, :w] = torch.tensor(b["word_labels"])
            word_mask[i, :w] = True
        return {"input_ids": input_ids, "attention_mask": attn,
                "word_index": word_index, "word_labels": word_labels,
                "word_mask": word_mask}
    return collate


# ----------------------------- 模型 ----------------------------- #
class BertTagger(nn.Module):
    def __init__(self, model_name: str, num_tags: int, use_crf: bool = True,
                 dropout: float = 0.1):
        super().__init__()
        self.bert = AutoModel.from_pretrained(model_name)
        self.use_crf = use_crf
        h = self.bert.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(h, num_tags)
        if use_crf:
            self.crf = CRF(num_tags)

    def _word_emissions(self, input_ids, attention_mask, word_index):
        out = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        seq = self.dropout(out.last_hidden_state)         # [B, S, H]
        em = self.classifier(seq)                          # [B, S, T]
        idx = word_index.unsqueeze(-1).expand(-1, -1, em.size(-1))  # [B, W, T]
        return em.gather(1, idx)                            # [B, W, T]

    def loss(self, input_ids, attention_mask, word_index, word_labels, word_mask):
        em = self._word_emissions(input_ids, attention_mask, word_index)
        if self.use_crf:
            return self.crf(em, word_labels, word_mask)
        return F.cross_entropy(em[word_mask], word_labels[word_mask])

    @torch.no_grad()
    def decode(self, input_ids, attention_mask, word_index, word_mask) -> List[List[int]]:
        em = self._word_emissions(input_ids, attention_mask, word_index)
        if self.use_crf:
            return self.crf.decode(em, word_mask)
        preds = em.argmax(-1)
        lengths = word_mask.long().sum(1)
        return [preds[b, : int(lengths[b])].tolist() for b in range(em.size(0))]


if __name__ == "__main__":
    import sys
    model_name = sys.argv[1] if len(sys.argv) > 1 else "bert-base-cased"
    label2id = {"O": 0, "B-PER": 1, "I-PER": 2, "B-LOC": 3, "I-LOC": 4}
    tok = AutoTokenizer.from_pretrained(model_name)
    exs = [
        {"tokens": ["John", "lives", "in", "New", "York"],
         "tags": ["B-PER", "O", "O", "B-LOC", "I-LOC"]},
        {"tokens": ["Mary", "visited", "Paris"], "tags": ["B-PER", "O", "B-LOC"]},
    ]
    feats = [encode_example(e["tokens"], e["tags"], tok, label2id) for e in exs]
    batch = make_bert_collate(tok.pad_token_id)(feats)
    print("batch:", {k: tuple(v.shape) for k, v in batch.items()})
    for use_crf in [True, False]:
        m = BertTagger(model_name, len(label2id), use_crf=use_crf)
        loss = m.loss(batch["input_ids"], batch["attention_mask"], batch["word_index"],
                      batch["word_labels"], batch["word_mask"])
        loss.backward()
        preds = m.decode(batch["input_ids"], batch["attention_mask"],
                         batch["word_index"], batch["word_mask"])
        assert [len(p) for p in preds] == [5, 3], preds
        print(f"use_crf={use_crf}  loss={loss.item():.4f}  pred_lens={[len(p) for p in preds]}")
    print("BertTagger self-test passed.")
