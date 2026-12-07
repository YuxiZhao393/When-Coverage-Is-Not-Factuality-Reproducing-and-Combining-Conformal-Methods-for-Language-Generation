"""Explicit partitions: legacy, author-referenced SAR, and strict NLI alternatives."""

import numpy as np


def check_partition(groups, n):
    """Validate a candidate partition and return it unchanged.

    groups 是候选位置索引的列表，n 为候选总数。每个位置必须恰好出现一次，
    且簇非空；重复文本仍保留不同采样位置。保证后续簇频率的分母确为 n。
    """
    flat = [i for g in groups for i in g]
    if any(not g for g in groups) or sorted(flat) != list(range(n)):
        raise ValueError("Each candidate must belong to exactly one nonempty cluster")
    return groups


def greedy_partition(equivalent, complete=False, order=None):
    """Assign candidates greedily using a boolean relation matrix.

    矩阵元素表示一对文本是否满足当前匹配规则；加入同一簇时检查双向关系。
    complete=False 只比较簇代表；True 与簇内每个成员比较，避免非传递链。
    order 控制遍历顺序，默认采样顺序。返回索引簇，不是真值标签或正确性判断。
    """
    eq = np.asarray(equivalent, dtype=bool)
    order = list(range(len(eq))) if order is None else list(order)
    if sorted(order) != list(range(len(eq))):
        raise ValueError("Invalid candidate order")
    groups = []
    for i in order:
        match = next(
            (
                g
                for g in groups
                if all(eq[i, j] and eq[j, i] for j in (g if complete else g[:1]))
            ),
            None,
        )
        if match is None:
            groups.append([i])
        else:
            match.append(i)
    return check_partition(groups, len(eq))


def sar_reference_partition(texts, bidirectional_noncontradiction):
    """Preserve SAR-style pairwise label overwrites in fixed order.

    先按首次出现顺序对文本去重，以原采样位置作为代表；相似关系为双向非矛盾，
    允许 neutral。遍历成对关系时按参考算法覆盖后者标签，再恢复重复位置。
    它不是连通分量算法，也不是严格双向蕴含。旧的不稳定 set 顺序诊断未保留。
    """
    unique = list(dict.fromkeys(texts))
    reps = [texts.index(t) for t in unique]
    labels = list(range(len(unique)))
    eq = np.asarray(bidirectional_noncontradiction, dtype=bool)
    for i in range(len(unique)):
        for j in range(i + 1, len(unique)):
            if eq[reps[i], reps[j]]:
                labels[j] = labels[i]
    buckets = {}
    for i, text in enumerate(texts):
        buckets.setdefault(labels[unique.index(text)], []).append(i)
    return check_partition(list(buckets.values()), len(texts))


def strict_partition(texts, bidirectional_entailment):
    # Canonical lexical order removes incidental input ordering, complete-link
    # membership prevents a non-transitive A~B, B~C chain from forcing A~C.
    """Require mutual entailment against every cluster member.

    texts 决定固定的字典序，关系矩阵提供已缓存的双向蕴含。
    调用 complete-link 贪心分组，避免 A~B、B~C 自动推出 A~C。
    “严格”只描述聚类，最终 coverage 仍使用原 STS-QA 正确性代理。
    """
    order = sorted(range(len(texts)), key=lambda i: (texts[i], i))
    return greedy_partition(bidirectional_entailment, complete=True, order=order)
