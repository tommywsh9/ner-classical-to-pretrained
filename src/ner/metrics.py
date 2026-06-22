"""实体级评测(seqeval)+ BIO 合法性统计,供所有模型(HMM / CRF / BiLSTM-CRF / BERT)共用。

- entity_metrics:实体级 P/R/F1(严格匹配,边界+类型都对才算对)。
- detailed_report:按实体类型分项的报告。
- illegal_transition_rate:非法 BIO 转移占比,用于量化 CRF 层对结构约束的作用。
"""
from __future__ import annotations

from typing import Dict, List

from seqeval.metrics import (
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)


def entity_metrics(y_true: List[List[str]], y_pred: List[List[str]]) -> Dict[str, float]:
    """实体级严格匹配 P/R/F1。y_* 为每句的 BIO 标签序列列表。"""
    return {
        "precision": float(precision_score(y_true, y_pred)),
        "recall": float(recall_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred)),
    }


def detailed_report(y_true: List[List[str]], y_pred: List[List[str]]) -> str:
    """按实体类型分项的 P/R/F1 文本报告。"""
    return classification_report(y_true, y_pred, digits=4)


def illegal_transition_rate(pred: List[List[str]]) -> float:
    """非法 BIO 转移占比。

    非法情形:O 后接 I-X;B-X / I-X 后接 I-Y(Y!=X)。softmax 解码常出现,
    CRF 的转移矩阵会显著压低该值——这是对比 BiLSTM vs BiLSTM-CRF 的关键定性指标。
    """
    total = 0
    illegal = 0
    for seq in pred:
        prev = "O"
        for tag in seq:
            total += 1
            if tag.startswith("I-"):
                ent = tag[2:]
                if prev == "O":
                    illegal += 1
                elif (prev.startswith("B-") or prev.startswith("I-")) and prev[2:] != ent:
                    illegal += 1
            prev = tag
    return illegal / max(total, 1)
