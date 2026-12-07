"""Independent demo score and paper Equations (1)/(2), with declared representatives."""

import numpy as np
from .clustering import check_partition


def cluster_frequencies(groups, n):
    """Compute cluster masses V_k/M, counting sampling positions.

    先检查所有候选恰好归属一个簇，再用簇大小除以采样总数。
    返回长度为 K 的数组，其总和为 1；不是在 M 个位置上再次归一化。
    """
    check_partition(groups, n)
    frequencies = np.array([len(g) / n for g in groups], dtype=float)
    assert np.isclose(frequencies.sum(), 1)
    return frequencies


def representatives(groups):
    """Choose the earliest sampled member of each cluster.

    每簇返回最小采样索引，与冻结实验的 first-representative 定义一致。
    即使严格聚类按文本排序处理，代表仍按原采样位置定义。
    本发布版不保留论文主路径未使用的 medoid 选项。
    """
    return [min(group) for group in groups]


def demo_candidate_score(similarity, threshold=0.7):
    """Recompute the released demo's position-normalized uncertainty.

    similarity 是 M×M 相似矩阵；每行统计达到阈值的邻居比例 f_j，
    再计算 U_j=1-f_j/sum(f)。返回每个采样位置的不确定性，越低越倾向保留。
    所有邻居数相等时都为 1-1/M，并不表示同样的语义集中程度。
    """
    m = np.asarray(similarity, dtype=float)
    f = (m >= threshold).mean(axis=1)
    if not f.sum():
        raise ValueError("Demo score has zero frequency mass")
    return 1 - f / f.sum()


def paper_conu_candidate_score(similarity, groups, lam=0.5, frequency_only=False):
    """Evaluate the paper-form score or its frequency-only ablation.

    输入为 M×M STS 矩阵和显式簇；lambda 默认 0.5。每个候选使用所属簇频率，
    完整式再加入与各簇代表的频率加权相似度，并按簇数 K 缩放。
    frequency_only=True 仅返回 1-F，保留与完整式相同的分组输入。
    输出长度 M，越低越倾向进入 ConU 预测集；不是 CF 的高分保留方向。
    """
    m = np.asarray(similarity, dtype=float)
    if (
        m.shape != (len(m), len(m))
        or not np.isfinite(m).all()
        or np.any((m < 0) | (m > 1))
    ):
        raise ValueError("Similarity must be a finite square matrix in [0,1]")
    f = cluster_frequencies(groups, len(m))
    reps = representatives(groups)
    own = np.zeros(len(m))
    for k, group in enumerate(groups):
        own[group] = f[k]
    scores = (
        1 - own
        if frequency_only
        else 1 - lam * own - (1 - lam) / len(groups) * (m[:, reps] @ f)
    )
    if not np.isfinite(scores).all() or np.any(
        (scores < -1e-10) | (scores > 1 + 1e-10)
    ):
        raise ValueError("Invalid ConU score")
    return scores
