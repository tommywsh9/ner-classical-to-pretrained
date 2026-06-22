"""特征工程 CRF(判别式经典基线,sklearn-crfsuite)。

手工特征:词形、前后缀、大小写/数字/词形状、上下文窗口、BOS/EOS。
与 HMM 统一接口:fit(sentences, tag_seqs) / predict(sentences)。
chinese=True 时跳过大小写类特征(对中文字级无意义),改用上下文字 + bigram。
"""
from __future__ import annotations

from typing import Dict, List

import sklearn_crfsuite


def _word_shape(w: str) -> str:
    s = []
    for ch in w:
        if ch.isupper():
            s.append("X")
        elif ch.islower():
            s.append("x")
        elif ch.isdigit():
            s.append("d")
        else:
            s.append(ch)
    return "".join(s)


def word2features(sent: List[str], i: int, chinese: bool = False) -> Dict:
    w = sent[i]
    feats = {"bias": 1.0, "word": w, "word.lower": w.lower()}
    if chinese:
        feats.update({"suf1": w[-1:], "pre1": w[:1]})
    else:
        feats.update({
            "word[-3:]": w[-3:], "word[-2:]": w[-2:],
            "word.isupper": w.isupper(), "word.istitle": w.istitle(),
            "word.isdigit": w.isdigit(), "shape": _word_shape(w),
        })
    # 上下文窗口 ±1（中文也用 bigram）
    if i > 0:
        pw = sent[i - 1]
        feats.update({"-1:word.lower": pw.lower(), "-1:istitle": pw.istitle()})
        if chinese:
            feats["-1:bigram"] = pw + w
    else:
        feats["BOS"] = True
    if i < len(sent) - 1:
        nw = sent[i + 1]
        feats.update({"+1:word.lower": nw.lower(), "+1:istitle": nw.istitle()})
        if chinese:
            feats["+1:bigram"] = w + nw
    else:
        feats["EOS"] = True
    return feats


class FeatureCRF:
    def __init__(self, c1=0.1, c2=0.1, max_iter=100, chinese=False):
        self.chinese = chinese
        self.crf = sklearn_crfsuite.CRF(
            algorithm="lbfgs", c1=c1, c2=c2, max_iterations=max_iter,
            all_possible_transitions=True,
        )

    def _feats(self, sent: List[str]) -> List[Dict]:
        return [word2features(sent, i, self.chinese) for i in range(len(sent))]

    def fit(self, sentences: List[List[str]], tag_seqs: List[List[str]]) -> "FeatureCRF":
        X = [self._feats(s) for s in sentences]
        self.crf.fit(X, tag_seqs)
        return self

    def predict(self, sentences: List[List[str]]) -> List[List[str]]:
        preds = self.crf.predict([self._feats(s) for s in sentences])
        return [list(seq) for seq in preds]  # 统一成 Python list（0.5 返回 ndarray）


if __name__ == "__main__":
    train_sents = [
        ["John", "lives", "in", "New", "York"],
        ["Mary", "works", "in", "London"],
        ["Bob", "visited", "Paris"],
    ] * 30
    train_tags = [
        ["B-PER", "O", "O", "B-LOC", "I-LOC"],
        ["B-PER", "O", "O", "B-LOC"],
        ["B-PER", "O", "B-LOC"],
    ] * 30
    crf = FeatureCRF(max_iter=50).fit(train_sents, train_tags)
    pred = crf.predict([["Mary", "lives", "in", "New", "York"]])
    print(pred[0])
    assert pred[0] == ["B-PER", "O", "O", "B-LOC", "I-LOC"], pred[0]
    print("FeatureCRF self-test passed.")
