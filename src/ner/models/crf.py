"""线性链条件随机场(CRF)层 —— 从零实现,本项目核心。

被 BiLSTM-CRF 与 BERT-CRF 复用。提供:
  - 负对数似然损失 nll_loss(发射分数 + 转移分数,前向算法算配分函数 Z);
  - Viterbi 解码 decode。
支持 padding mask。约定 batch_first:emissions [B, L, T],tags/mask [B, L]。

正确性由 __main__ 中与暴力枚举对拍保证(小标签集上配分函数、最优路径完全一致)。
"""
from __future__ import annotations

from typing import List, Optional

import torch
import torch.nn as nn


class CRF(nn.Module):
    def __init__(self, num_tags: int):
        super().__init__()
        self.num_tags = num_tags
        # transitions[i, j] = 从标签 i 转移到标签 j 的分数
        self.transitions = nn.Parameter(torch.empty(num_tags, num_tags))
        self.start_transitions = nn.Parameter(torch.empty(num_tags))
        self.end_transitions = nn.Parameter(torch.empty(num_tags))
        nn.init.uniform_(self.transitions, -0.1, 0.1)
        nn.init.uniform_(self.start_transitions, -0.1, 0.1)
        nn.init.uniform_(self.end_transitions, -0.1, 0.1)

    def forward(self, emissions, tags, mask):
        """返回 batch 平均负对数似然(标量损失)。"""
        log_Z = self._compute_normalizer(emissions, mask)       # [B]
        gold = self._compute_score(emissions, tags, mask)       # [B]
        return (log_Z - gold).mean()

    # gold 路径分数:start + 发射 + 转移 + end
    def _compute_score(self, emissions, tags, mask):
        B, L, T = emissions.shape
        mask = mask.to(emissions.dtype)
        score = self.start_transitions[tags[:, 0]]
        score = score + emissions[torch.arange(B), 0, tags[:, 0]]
        for t in range(1, L):
            trans = self.transitions[tags[:, t - 1], tags[:, t]]
            emit = emissions[torch.arange(B), t, tags[:, t]]
            score = score + (trans + emit) * mask[:, t]
        # 最后一个有效位置的标签 -> end_transitions
        last_idx = mask.long().sum(1) - 1                        # [B]
        last_tags = tags[torch.arange(B), last_idx]
        score = score + self.end_transitions[last_tags]
        return score

    # 配分函数 log Z:前向算法(log-sum-exp)
    def _compute_normalizer(self, emissions, mask):
        B, L, T = emissions.shape
        alpha = self.start_transitions.unsqueeze(0) + emissions[:, 0]   # [B, T]
        for t in range(1, L):
            # broadcast: [B, T_prev, 1] + [T_prev, T_next] + [B, 1, T_next]
            score = alpha.unsqueeze(2) + self.transitions.unsqueeze(0) \
                + emissions[:, t].unsqueeze(1)
            new_alpha = torch.logsumexp(score, dim=1)                   # [B, T]
            m = mask[:, t].unsqueeze(1)
            alpha = torch.where(m, new_alpha, alpha)
        alpha = alpha + self.end_transitions.unsqueeze(0)
        return torch.logsumexp(alpha, dim=1)                           # [B]

    @torch.no_grad()
    def decode(self, emissions, mask) -> List[List[int]]:
        """Viterbi 解码,返回每句的最优标签 id 序列(已按 mask 去除 padding)。"""
        B, L, T = emissions.shape
        history = []
        score = self.start_transitions.unsqueeze(0) + emissions[:, 0]   # [B, T]
        for t in range(1, L):
            broadcast = score.unsqueeze(2) + self.transitions.unsqueeze(0)  # [B,T_prev,T_next]
            best_score, best_prev = broadcast.max(dim=1)                # [B, T]
            new_score = best_score + emissions[:, t]
            m = mask[:, t].unsqueeze(1)
            score = torch.where(m, new_score, score)
            history.append(best_prev)
        score = score + self.end_transitions.unsqueeze(0)

        lengths = mask.long().sum(1)
        best_paths = []
        for b in range(B):
            Lb = int(lengths[b].item())
            last = int(score[b].argmax().item())
            best = [last]
            # history[t] 对应 t=1..L-1;只回溯前 Lb 步
            for t in range(Lb - 2, -1, -1):
                last = int(history[t][b, last].item())
                best.append(last)
            best.reverse()
            best_paths.append(best)
        return best_paths


# ----------------------- 与暴力枚举对拍的自测 ----------------------- #
def _brute_force(crf: CRF, emissions: torch.Tensor):
    """单句:枚举所有标签序列,返回 (logZ, 最优路径)。emissions [L, T]。"""
    import itertools
    L, T = emissions.shape
    all_scores = []
    paths = list(itertools.product(range(T), repeat=L))
    for path in paths:
        s = crf.start_transitions[path[0]] + emissions[0, path[0]]
        for t in range(1, L):
            s = s + crf.transitions[path[t - 1], path[t]] + emissions[t, path[t]]
        s = s + crf.end_transitions[path[-1]]
        all_scores.append(s)
    scores = torch.stack(all_scores)
    logZ = torch.logsumexp(scores, dim=0)
    best = paths[int(scores.argmax())]
    return logZ, list(best)


if __name__ == "__main__":
    torch.manual_seed(0)
    T, L = 4, 5
    crf = CRF(T)
    with torch.no_grad():
        crf.transitions.uniform_(-1, 1)
        crf.start_transitions.uniform_(-1, 1)
        crf.end_transitions.uniform_(-1, 1)
    emissions = torch.randn(1, L, T)
    mask = torch.ones(1, L, dtype=torch.bool)

    logZ = crf._compute_normalizer(emissions, mask)[0]
    path = crf.decode(emissions, mask)[0]
    bf_logZ, bf_path = _brute_force(crf, emissions[0])
    print(f"logZ  forward={logZ.item():.6f}  brute={bf_logZ.item():.6f}")
    print(f"path  viterbi={path}  brute={bf_path}")
    assert torch.allclose(logZ, bf_logZ, atol=1e-4), "配分函数与暴力枚举不一致!"
    assert path == bf_path, "Viterbi 与暴力枚举最优路径不一致!"

    # 变长 mask + 梯度流测试
    em = torch.randn(2, L, T, requires_grad=True)
    msk = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 0, 0]], dtype=torch.bool)
    tags = torch.randint(0, T, (2, L))
    loss = crf(em, tags, msk)
    loss.backward()
    assert em.grad is not None and torch.isfinite(loss), "梯度/损失异常"
    print(f"masked nll loss={loss.item():.4f}, grad ok")
    print("CRF self-test passed (forward & viterbi match brute force).")
