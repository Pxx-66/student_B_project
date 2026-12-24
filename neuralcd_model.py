# -*- coding: utf-8 -*-
"""
NeuralCD 模型（Neural Cognitive Diagnosis，神经认知诊断）
=========================================================

核心思想
--------
NeuralCD 把认知诊断看成一个「学生-题目」交互建模任务：

    x = q_i ⊙ (h_i - θ_j) * d_i
    y = sigmoid(MLP(x))

其中
    θ_j : 学生 j 的 K 维能力向量（K = 知识点数）
    h_i : 题目 i 的 K 维难度向量
    d_i : 题目 i 的区分度（标量，经 softplus 保证为正）
    q_i : 题目 i 在知识点上的关联向量（Q 矩阵的一行，0/1）
    ⊙   : 逐元素乘

直观解释：题目对某知识点的"挑战" = 该维难度与学生能力的差，
再乘以区分度放大，最后用 MLP 学一个非线性映射到答对概率。

知识点掌握概率定义为：

    mastery[j, k] = sigmoid(θ[j, k])

与 MIRT 版本保持一致，因此两套模型产出的
掌握度矩阵 / CSV / 热力图可以直接横向对比。

与 MIRT 的区别
--------------
MIRT 只用「单维」a·θ−b 线性结构；NeuralCD 用完整的 K 维向量，
并通过 Q 矩阵让一道题同时关联多个知识点（XES3G5M 尤为明显），
再用 MLP 捕捉非线性交互，表达能力更强。

训练策略（两阶段，与 MIRT 一致）
--------------------------------
阶段 1  用官方 train 交互训练全部参数（θ、h、d、MLP）
阶段 2  冻结 h、d、MLP，只优化 test 学生的 θ，使其拟合 test 作答
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# 模型
# --------------------------------------------------------------------------- #

class NeuralCD(nn.Module):
    """
    神经认知诊断模型。

    参数
    ----
    n_students : 学生总数（train + test）
    n_items    : 题目总数
    n_skills   : 知识点总数
    Q          : (n_items, n_skills) 题目-知识点关联矩阵
    hidden     : MLP 隐藏层宽度
    dropout    : dropout 比例，抑制过拟合
    """

    def __init__(self, n_students: int, n_items: int, n_skills: int,
                 Q: np.ndarray, hidden: int = 64, dropout: float = 0.2):
        super().__init__()
        self.n_students = n_students
        self.n_items = n_items
        self.n_skills = n_skills

        # Q 矩阵不参与训练
        self.register_buffer("Q", torch.as_tensor(Q, dtype=torch.float32))

        # 学生能力
        self.theta = nn.Embedding(n_students, n_skills)
        # 题目难度（每个知识点一维）
        self.h = nn.Embedding(n_items, n_skills)
        # 题目区分度（原始值，前向过 softplus 保证为正）
        self.d_raw = nn.Embedding(n_items, 1)

        # 交互函数：K 维 -> 1
        self.mlp = nn.Sequential(
            nn.Linear(n_skills, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, max(hidden // 2, 8)),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(max(hidden // 2, 8), 1),
        )

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.normal_(self.theta.weight, mean=0.0, std=0.1)
        nn.init.normal_(self.h.weight, mean=0.0, std=0.1)
        # softplus(0.5) ≈ 0.97，区分度从 1 附近起步
        nn.init.normal_(self.d_raw.weight, mean=0.5, std=0.1)

    # ---------------------------------------------------------------- 前向

    def forward(self, student_ids: torch.Tensor, item_ids: torch.Tensor) -> torch.Tensor:
        """返回答对概率，形状 (B,)。"""
        theta = self.theta(student_ids)                       # (B, K)
        h = self.h(item_ids)                                  # (B, K)
        d = F.softplus(self.d_raw(item_ids))                  # (B, 1)
        q = self.Q[item_ids]                                  # (B, K)

        x = q * (h - theta) * d                               # (B, K)
        return torch.sigmoid(self.mlp(x)).squeeze(-1)

    # ---------------------------------------------------------------- 掌握度

    @torch.no_grad()
    def mastery(self, student_ids: Optional[torch.Tensor] = None) -> np.ndarray:
        """返回掌握概率矩阵 sigmoid(theta)，默认全部学生。"""
        weight = self.theta.weight
        if student_ids is not None:
            weight = weight[student_ids]
        return torch.sigmoid(weight).cpu().numpy().astype(np.float32)

    @torch.no_grad()
    def item_params(self) -> dict:
        """
        导出每道题的难度与区分度，供可视化。

        难度：h 在 Q 覆盖维度上的均值（题目考察的知识点上的平均难度）
        区分度：softplus(d_raw)
        """
        q = self.Q.cpu().numpy()
        h = self.h.weight.cpu().numpy()
        d = F.softplus(self.d_raw.weight).squeeze(-1).cpu().numpy()

        counts = q.sum(axis=1)
        counts[counts == 0] = 1.0
        difficulty = (q * h).sum(axis=1) / counts
        return {"difficulty": difficulty.astype(np.float32),
                "discrimination": d.astype(np.float32)}

    @torch.no_grad()
    def skill_params(self) -> dict:
        """
        把题目级参数聚合到知识点级，便于和 MIRT 的 skill_params 对比。

        每个知识点的难度 / 区分度 = 考察该知识点的所有题目的平均值。
        """
        q = self.Q.cpu().numpy()
        h = self.h.weight.cpu().numpy()
        d = F.softplus(self.d_raw.weight).squeeze(-1).cpu().numpy()

        counts = q.sum(axis=0)
        counts[counts == 0] = 1.0

        # h 是每个题目在每一知识点维度上的难度，按列取被考察位置的平均
        skill_diff = (q * h).sum(axis=0) / counts
        skill_disc = (q * d[:, None]).sum(axis=0) / counts
        return {"difficulty": skill_diff.astype(np.float32),
                "discrimination": skill_disc.astype(np.float32)}


# --------------------------------------------------------------------------- #
# 指标
# --------------------------------------------------------------------------- #

def _auc(labels: np.ndarray, scores: np.ndarray) -> float:
    """AUC（不依赖 sklearn；全 0/全 1 时返回 0.5）。"""
    labels = labels.astype(np.int32)
    if labels.min() == labels.max():
        return 0.5

    order = np.argsort(scores)
    ranks = np.empty(len(scores), dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1, dtype=np.float64)

    # 并列分数取平均秩
    sorted_scores = scores[order]
    i = 0
    while i < len(sorted_scores):
        j = i
        while j + 1 < len(sorted_scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + j + 2) / 2.0
        i = j + 1

    n_pos = int(labels.sum())
    n_neg = len(labels) - n_pos
    return float((ranks[labels == 1].sum() - n_pos * (n_pos + 1) / 2.0)
                 / (n_pos * n_neg))


# --------------------------------------------------------------------------- #
# 训练
# --------------------------------------------------------------------------- #

@dataclass
class TrainHistory:
    """记录每轮训练指标。"""
    train_loss: List[float] = field(default_factory=list)
    train_auc: List[float] = field(default_factory=list)
    best_epoch: int = 0
    best_auc: float = 0.0
    seconds: float = 0.0


def train_neuralcd(
    model: NeuralCD,
    students: np.ndarray,
    items: np.ndarray,
    responses: np.ndarray,
    *,
    epochs: int = 15,
    batch_size: int = 2048,
    lr: float = 1e-3,
    weight_decay: float = 1e-5,
    eval_frac: float = 0.1,
    seed: int = 42,
    verbose: bool = True,
) -> TrainHistory:
    """阶段 1：用 train 交互训练全部参数。"""
    import time

    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    n = len(students)
    perm = rng.permutation(n)
    n_eval = max(1, int(n * eval_frac))
    eval_idx, fit_idx = perm[:n_eval], perm[n_eval:]

    s_fit = torch.as_tensor(students[fit_idx], dtype=torch.long)
    i_fit = torch.as_tensor(items[fit_idx], dtype=torch.long)
    r_fit = torch.as_tensor(responses[fit_idx], dtype=torch.float32)

    s_eval = torch.as_tensor(students[eval_idx], dtype=torch.long)
    i_eval = torch.as_tensor(items[eval_idx], dtype=torch.long)
    r_eval = responses[eval_idx]

    optimizer = torch.optim.Adam(model.parameters(), lr=lr,
                                 weight_decay=weight_decay)
    criterion = nn.BCELoss()

    history = TrainHistory()
    best_state = None
    start = time.time()

    for ep in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(s_fit))
        total_loss, n_batch = 0.0, 0

        for st in range(0, len(s_fit), batch_size):
            idx = order[st:st + batch_size]
            p = model(s_fit[idx], i_fit[idx])
            loss = criterion(p, r_fit[idx])

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

            total_loss += loss.item()
            n_batch += 1

        model.eval()
        with torch.no_grad():
            p_eval = model(s_eval, i_eval).numpy()
        auc = _auc(r_eval, p_eval)

        history.train_loss.append(total_loss / max(n_batch, 1))
        history.train_auc.append(auc)

        if auc > history.best_auc:
            history.best_auc = auc
            history.best_epoch = ep
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

        if verbose:
            print(f"  [阶段1] epoch {ep:2d}/{epochs} | "
                  f"loss={history.train_loss[-1]:.4f} | auc={auc:.4f}", flush=True)

    if best_state is not None:
        model.load_state_dict(best_state)

    history.seconds = time.time() - start
    return history


# --------------------------------------------------------------------------- #
# 推断
# --------------------------------------------------------------------------- #

@torch.no_grad()
def _frozen_item_parts(model: NeuralCD):
    """推断阶段预取与题目相关的常量：h、d、Q、MLP 参数。"""
    return (
        model.h.weight.detach(),
        F.softplus(model.d_raw.weight).detach(),
        model.Q,
        [p.detach() for p in model.mlp.parameters()],
    )


def infer_test_theta(
    model: NeuralCD,
    students_local: np.ndarray,
    items: np.ndarray,
    responses: np.ndarray,
    n_test_students: int,
    *,
    epochs: int = 10,
    batch_size: int = 2048,
    lr: float = 0.05,
    seed: int = 42,
    verbose: bool = True,
) -> np.ndarray:
    """
    阶段 2：冻结题目参数与 MLP，只优化 test 学生的 theta。

    students_local 必须是 [0, n_test_students) 内的局部编号。
    返回 (n_test_students, K) 的原始能力矩阵 theta。
    """
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    students_local = np.asarray(students_local)
    if students_local.size and (
        students_local.min() < 0 or students_local.max() >= n_test_students
    ):
        raise ValueError(
            f"students_local 取值应在 [0, {n_test_students}) 内，"
            f"实际范围 [{students_local.min()}, {students_local.max()}]。"
            "请先把全局学生编号减去 n_train_students 再传入。"
        )

    # 冻结全部参数
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()

    H, D, Q, _ = _frozen_item_parts(model)
    K = model.n_skills

    theta = nn.Parameter(torch.zeros(n_test_students, K))
    optimizer = torch.optim.Adam([theta], lr=lr)
    criterion = nn.BCELoss()

    s_t = torch.as_tensor(students_local, dtype=torch.long)
    i_t = torch.as_tensor(items, dtype=torch.long)
    r_t = torch.as_tensor(responses, dtype=torch.float32)

    for ep in range(1, epochs + 1):
        order = torch.randperm(len(s_t))
        total, nb = 0.0, 0
        for st in range(0, len(s_t), batch_size):
            idx = order[st:st + batch_size]
            th = theta[s_t[idx]]          # (B, K)
            x = Q[i_t[idx]] * (H[i_t[idx]] - th) * D[i_t[idx]]
            p = torch.sigmoid(model.mlp(x)).squeeze(-1)
            loss = criterion(p, r_t[idx])

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item()
            nb += 1

        if verbose and (ep == 1 or ep % 5 == 0 or ep == epochs):
            print(f"  [阶段2] epoch {ep:2d}/{epochs} | "
                  f"infer_loss={total / max(nb, 1):.4f}", flush=True)

    with torch.no_grad():
        return theta.detach().cpu().numpy().astype(np.float32)


# --------------------------------------------------------------------------- #
# 预测与评估
# --------------------------------------------------------------------------- #

def mastery_from_theta(theta: np.ndarray) -> np.ndarray:
    """能力 theta -> 掌握概率 sigmoid(theta)。"""
    return (1.0 / (1.0 + np.exp(-theta))).astype(np.float32)


@torch.no_grad()
def predict_with_theta(
    model: NeuralCD,
    theta: np.ndarray,
    students_local: np.ndarray,
    items: np.ndarray,
) -> np.ndarray:
    """用给定的 theta 计算答对概率，用于评估阶段 2 的推断质量。"""
    H, D, Q, _ = _frozen_item_parts(model)

    th = torch.as_tensor(theta[students_local], dtype=torch.float32)
    i_t = torch.as_tensor(items, dtype=torch.long)
    x = Q[i_t] * (H[i_t] - th) * D[i_t]
    return torch.sigmoid(model.mlp(x)).squeeze(-1).numpy()


def evaluate(model: NeuralCD, students: np.ndarray, items: np.ndarray,
             responses: np.ndarray, theta_override: Optional[np.ndarray] = None,
             students_local: Optional[np.ndarray] = None) -> float:
    """
    计算 AUC。

    theta_override 为 None 时直接用模型内部的 theta（阶段 1 的 train 学生）；
    否则用外部传入的 theta（阶段 2 推断出的 test 学生能力）。
    """
    if theta_override is None:
        with torch.no_grad():
            s = torch.as_tensor(students, dtype=torch.long)
            i = torch.as_tensor(items, dtype=torch.long)
            preds = model(s, i).numpy()
    else:
        preds = predict_with_theta(model, theta_override, students_local, items)

    return _auc(responses, preds)
