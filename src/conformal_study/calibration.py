"""Different calibration events and quantile conventions remain explicit."""

import math
import numpy as np


def quantile(scores, target, convention="paper"):
    """Select a finite-sample threshold with an explicit legacy convention.

    参数 scores 是一维校准分数；target 是 0.8/0.9 等可靠性目标，不是 alpha。
    先取 k=ceil((n+1)*target)。paper 选择排序后的第 k 个值；demo 保留
    历史 NumPy higher 分位数行为，两者可能相差一个秩。k>n 时返回正无穷。
    返回的是全局筛选阈值，不是某个答案正确的概率。
    """
    values = np.asarray(scores, dtype=float)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError("Expected a nonempty finite calibration vector")
    if not 0 < target < 1:
        raise ValueError("Target must be between zero and one")
    k = math.ceil((len(values) + 1) * target)
    if k > len(values):
        return float("inf")
    if convention == "demo":
        return float(np.quantile(values, k / len(values), method="higher"))
    if convention != "paper":
        raise ValueError(f"Unknown convention: {convention}")
    return float(np.sort(values)[k - 1])


def response_error_score(scores, labels, acceptable=("Y", "S")):
    """Find the highest-scored unacceptable claim in one response.

    输入为同一篇回答的声明分数和标签，长度必须一致；Y/S 默认合格。
    只在校准/评价阶段读取标签，评分器不调用本函数。N/U 中分数最高的项
    最难被过滤，因此用 max 而不是均值；没有 N/U 时返回历史低哨兵。
    这个题级分数使校准单位为整篇回答，而非彼此相关的单条声明。
    """
    if len(scores) != len(labels):
        raise ValueError("Scores and labels must align")
    return max(
        (float(s) for s, label in zip(scores, labels) if label not in acceptable),
        default=-100000.0,
    )


def check_partition(partition, universe):
    """Reject duplicate IDs, overlap and missing formal examples.

    校准与测试在当前划分中必须互斥，二者并集恰好等于正式样本集合。
    这里不要求不同重复划分之间互斥；1000 次划分会复用同一批人物。
    验证失败直接抛异常，避免静默丢题或将开发题混入测试。
    """
    cal, test = partition["calibration"], partition["test"]
    if len(set(cal)) != len(cal) or len(set(test)) != len(test) or set(cal) & set(test):
        raise ValueError("Duplicate or overlapping partition IDs")
    if set(cal) | set(test) != set(universe):
        raise ValueError("Partition does not cover the formal dataset")
