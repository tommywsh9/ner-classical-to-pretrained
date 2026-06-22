"""HMM 序列标注器(生成式经典基线,从零实现)。

状态 = BIO 标签,观测 = 词。最大似然估计 初始/转移/发射 概率(加 k 平滑),
Viterbi 解码。未登录词用平滑后的均匀发射概率处理。

接口与全项目统一:
    fit(sentences: List[List[str]], tag_seqs: List[List[str]])
    predict(sentences: List[List[str]]) -> List[List[str]]
"""
from __future__ import annotations

from collections import defaultdict
from typing import Dict, List

import numpy as np


class HMMTagger:
    def __init__(self, smoothing: float = 1e-3):
        self.k = smoothing
        self.tags: List[str] = []
        self.tag2i: Dict[str, int] = {}
        self.word2i: Dict[str, int] = {}
        self.log_init: np.ndarray | None = None      # [T]
        self.log_trans: np.ndarray | None = None     # [T, T]  trans[i, j] = P(j | i)
        self.log_emit: np.ndarray | None = None      # [T, V]
        self.log_emit_unk: np.ndarray | None = None  # [T] 未登录词发射

    def fit(self, sentences: List[List[str]], tag_seqs: List[List[str]]) -> "HMMTagger":
        tag_set = sorted({t for seq in tag_seqs for t in seq})
        vocab = sorted({w for s in sentences for w in s})
        self.tags = tag_set
        self.tag2i = {t: i for i, t in enumerate(tag_set)}
        self.word2i = {w: i for i, w in enumerate(vocab)}
        T, V = len(tag_set), len(vocab)

        init = np.zeros(T)
        trans = np.zeros((T, T))
        emit = np.zeros((T, V))

        for s, seq in zip(sentences, tag_seqs):
            if not seq:
                continue
            init[self.tag2i[seq[0]]] += 1
            for t in range(len(seq)):
                ti = self.tag2i[seq[t]]
                emit[ti, self.word2i[s[t]]] += 1
                if t > 0:
                    trans[self.tag2i[seq[t - 1]], ti] += 1

        k = self.k
        # 初始
        self.log_init = np.log((init + k) / (init.sum() + k * T))
        # 转移:按行(上一个状态)归一
        self.log_trans = np.log((trans + k) / (trans.sum(1, keepdims=True) + k * T))
        # 发射:加 k 平滑,并为未登录词预留一份概率质量
        emit_den = emit.sum(1, keepdims=True) + k * (V + 1)
        self.log_emit = np.log((emit + k) / emit_den)
        self.log_emit_unk = np.log(k / emit_den.squeeze(1))
        return self

    def _emit_col(self, word: str) -> np.ndarray:
        j = self.word2i.get(word)
        if j is None:
            return self.log_emit_unk
        return self.log_emit[:, j]

    def _viterbi(self, tokens: List[str]) -> List[str]:
        if not tokens:
            return []
        T = len(self.tags)
        n = len(tokens)
        dp = np.full((n, T), -np.inf)
        bp = np.zeros((n, T), dtype=int)
        dp[0] = self.log_init + self._emit_col(tokens[0])
        for t in range(1, n):
            # scores[i, j] = dp[t-1, i] + trans[i, j]
            scores = dp[t - 1][:, None] + self.log_trans
            bp[t] = scores.argmax(0)
            dp[t] = scores.max(0) + self._emit_col(tokens[t])
        # 回溯
        path = [int(dp[-1].argmax())]
        for t in range(n - 1, 0, -1):
            path.append(int(bp[t, path[-1]]))
        path.reverse()
        return [self.tags[i] for i in path]

    def predict(self, sentences: List[List[str]]) -> List[List[str]]:
        return [self._viterbi(s) for s in sentences]


if __name__ == "__main__":
    # 合成自测:两类实体的玩具语料,验证 Viterbi 能学到边界结构
    train_sents = [
        ["John", "lives", "in", "New", "York"],
        ["Mary", "works", "in", "London"],
        ["Bob", "visited", "Paris"],
    ] * 50
    train_tags = [
        ["B-PER", "O", "O", "B-LOC", "I-LOC"],
        ["B-PER", "O", "O", "B-LOC"],
        ["B-PER", "O", "B-LOC"],
    ] * 50
    hmm = HMMTagger().fit(train_sents, train_tags)
    test = [["Mary", "lives", "in", "New", "York"], ["Bob", "visited", "London"]]
    preds = hmm.predict(test)
    for s, p in zip(test, preds):
        print(list(zip(s, p)))
    assert preds[0] == ["B-PER", "O", "O", "B-LOC", "I-LOC"], preds[0]
    assert preds[1] == ["B-PER", "O", "B-LOC"], preds[1]
    print("HMM self-test passed.")
