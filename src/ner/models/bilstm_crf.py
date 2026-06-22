"""BiLSTM(-CRF)序列标注模型,从零搭建。

结构:char-CNN(可选)+ 词向量 → BiLSTM → 线性发射 → CRF 头(可选)。
use_crf 开关:True=CRF 头(本项目核心);False=softmax + 交叉熵(消融对照)。
use_char 开关:字符级 CNN 编码开/关。
"""
from __future__ import annotations

from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from .crf import CRF


class CharCNN(nn.Module):
    def __init__(self, num_chars, char_dim=30, out_dim=30, kernel=3, pad_idx=0):
        super().__init__()
        self.emb = nn.Embedding(num_chars, char_dim, padding_idx=pad_idx)
        self.conv = nn.Conv1d(char_dim, out_dim, kernel_size=kernel, padding=kernel // 2)
        self.pad_idx = pad_idx

    def forward(self, char):  # char [B, L, W]
        B, L, W = char.shape
        m = (char != self.pad_idx)                       # [B, L, W]
        x = self.emb(char).view(B * L, W, -1).transpose(1, 2)   # [B*L, char_dim, W]
        x = self.conv(x)                                  # [B*L, out_dim, W]
        # 屏蔽 pad 字符位置后做 max-pool
        mask = m.view(B * L, 1, W)
        x = x.masked_fill(~mask, float("-inf"))
        x, _ = x.max(dim=2)                               # [B*L, out_dim]
        x = torch.where(torch.isfinite(x), x, torch.zeros_like(x))  # 全 pad 的词置 0
        return x.view(B, L, -1)


class BiLSTMTagger(nn.Module):
    def __init__(self, num_words, num_chars, num_tags, word_dim=100, char_dim=30,
                 char_cnn_dim=30, hidden=200, dropout=0.5, use_char=True, use_crf=True,
                 pad_idx=0, pretrained: Optional[torch.Tensor] = None):
        super().__init__()
        self.use_char = use_char
        self.use_crf = use_crf
        self.num_tags = num_tags
        self.pad_idx = pad_idx

        self.word_emb = nn.Embedding(num_words, word_dim, padding_idx=pad_idx)
        if pretrained is not None:
            self.word_emb.weight.data.copy_(pretrained)
        in_dim = word_dim
        if use_char:
            self.char_cnn = CharCNN(num_chars, char_dim, char_cnn_dim, pad_idx=pad_idx)
            in_dim += char_cnn_dim

        self.dropout = nn.Dropout(dropout)
        self.lstm = nn.LSTM(in_dim, hidden, num_layers=1, bidirectional=True,
                            batch_first=True)
        self.hidden2tag = nn.Linear(hidden * 2, num_tags)
        if use_crf:
            self.crf = CRF(num_tags)

    def _emissions(self, word, char, lengths):
        x = self.word_emb(word)
        if self.use_char:
            x = torch.cat([x, self.char_cnn(char)], dim=-1)
        x = self.dropout(x)
        packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True,
                                      enforce_sorted=False)
        out, _ = self.lstm(packed)
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=word.size(1))
        out = self.dropout(out)
        return self.hidden2tag(out)                       # [B, L, T]

    def loss(self, word, char, tag, mask, lengths):
        em = self._emissions(word, char, lengths)
        if self.use_crf:
            return self.crf(em, tag, mask)
        # softmax + 交叉熵(仅 mask 内位置)
        return F.cross_entropy(em[mask], tag[mask])

    @torch.no_grad()
    def decode(self, word, char, mask, lengths) -> List[List[int]]:
        em = self._emissions(word, char, lengths)
        if self.use_crf:
            return self.crf.decode(em, mask)
        preds = em.argmax(-1)                             # [B, L]
        out = []
        for b in range(word.size(0)):
            Lb = int(lengths[b].item())
            out.append(preds[b, :Lb].tolist())
        return out


if __name__ == "__main__":
    torch.manual_seed(0)
    B, L, W, NW, NC, NT = 3, 7, 5, 50, 20, 9
    word = torch.randint(1, NW, (B, L))
    char = torch.randint(1, NC, (B, L, W))
    tag = torch.randint(0, NT, (B, L))
    lengths = torch.tensor([7, 5, 3])
    mask = torch.arange(L)[None, :] < lengths[:, None]
    word[~mask] = 0
    for use_crf in [True, False]:
        for use_char in [True, False]:
            m = BiLSTMTagger(NW, NC, NT, use_crf=use_crf, use_char=use_char)
            loss = m.loss(word, char, tag, mask, lengths)
            loss.backward()
            preds = m.decode(word, char, mask, lengths)
            assert torch.isfinite(loss), "loss 非有限"
            assert [len(p) for p in preds] == lengths.tolist(), "解码长度不符"
            print(f"use_crf={use_crf} use_char={use_char}  loss={loss.item():.4f}  "
                  f"pred_lens={[len(p) for p in preds]}")
    print("BiLSTM-CRF self-test passed.")
