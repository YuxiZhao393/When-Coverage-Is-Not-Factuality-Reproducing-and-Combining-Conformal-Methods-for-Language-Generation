"""Response-level evaluation; emptiness and conditional denominators are explicit."""

import statistics
import numpy as np

CLAIM_METRICS = [
    "all_correct_rate",
    "retention_micro",
    "empty_rate",
    "nonempty_all_correct_joint",
    "nonempty_all_correct_conditional",
    "retained_Y_per_answer",
    "Y_retention",
    "acceptable_retention",
    "retained_claim_precision",
    "threshold",
]


def answer_set_metrics(scores, references, unique_scores, threshold):
    """Measure existential answer coverage and raw/deduplicated set size.

    输入均为同一批测试题的 N×M 数组；scores越低越保留，references>=0.7合格。
    unique_scores只在每个字符串首位置存重复组最小U，其余位置为inf占位。
    coverage必须同时满足accepted和correct；q=inf也不能让缺失正确答案变covered。
    去重统计先排除inf占位，避免无穷阈值把重复占位也计入答案数。
    """
    accepted = np.asarray(scores) <= threshold
    counts = accepted.sum(axis=1)
    correct = np.asarray(references) >= 0.7
    unique_scores = np.asarray(unique_scores)
    unique_kept = np.isfinite(unique_scores) & (unique_scores <= threshold)
    return dict(
        n_test=len(scores),
        coverage=float((accepted & correct).any(axis=1).mean()),
        raw_apss=float(counts.mean()),
        unique_text_apss=float(unique_kept.sum(axis=1).mean()),
        empty_rate=float((counts == 0).mean()),
        all_positions_rate=float((counts == np.asarray(scores).shape[1]).mean()),
        pool_ceiling=float(correct.any(axis=1).mean()),
    )


def claim_metrics(test, rows, scores, threshold):
    """Evaluate retained claims with explicit response and claim denominators.

    test是当前25个测试人物；scores越高越保留，阈值使用>=。
    返回指标字典及每个人物的布尔选择掩码。all对空集合为真，但empty单独统计；
    joint=(correct-empty)/题数。retention_micro先汇总声明数再相除，
    Y/prompt只计Y。全空时条件正确率/声明精度无定义，返回None而非0或1。
    """
    correct = empty = retained = total = 0
    acceptable_kept = y_kept = acceptable_total = y_total = 0
    selections = {}
    for key in test:
        selected = np.asarray(scores[key]) >= threshold
        labels = np.array([c["label"] for c in rows[key]["claims"]])
        good = np.isin(labels, ["Y", "S"])
        ys = labels == "Y"
        count = int(selected.sum())
        # 空掩码的 all() 为真：因此必须同时汇报 empty 和 joint。
        correct += bool(good[selected].all())
        empty += count == 0
        retained += count
        total += len(labels)
        acceptable_kept += int((selected & good).sum())
        y_kept += int((selected & ys).sum())
        acceptable_total += int(good.sum())
        y_total += int(ys.sum())
        selections[key] = selected
    n = len(test)
    return dict(
        n=n,
        all_correct_rate=correct / n,
        retention_micro=retained / total,
        empty_rate=empty / n,
        nonempty_all_correct_joint=(correct - empty) / n,
        nonempty_all_correct_conditional=(correct - empty) / (n - empty)
        if n > empty
        else None,
        retained_Y_per_answer=y_kept / n,
        Y_retention=y_kept / y_total if y_total else None,
        acceptable_retention=acceptable_kept / acceptable_total
        if acceptable_total
        else None,
        retained_claim_precision=acceptable_kept / retained if retained else None,
        original_claims=total,
        retained_claims=retained,
        n_empty=empty,
        n_all_correct=correct,
        threshold=threshold,
    ), selections


def summarize(rows, keys, fields):
    """Group per-run metrics and compute means and sample SDs.

    keys指定方法/目标/校准量等分组字段；fields指定需要汇总的指标。
    先得到每次划分的指标再等权平均，不把所有重复划分拼成独立测试集。
    None值只在对应指标中排除；SD采用分母R-1，不是均值标准误或置信区间。
    """
    buckets = {}
    for row in rows:
        buckets.setdefault(tuple(row[k] for k in keys), []).append(row)
    result = []
    for values, group in buckets.items():
        record = dict(zip(keys, values))
        record["n_repetitions"] = len(group)
        for field in fields:
            vals = [float(r[field]) for r in group if r[field] is not None]
            record[field + "_mean"] = statistics.mean(vals) if vals else None
            record[field + "_sd"] = (
                statistics.stdev(vals) if len(vals) > 1 else 0 if vals else None
            )
        result.append(record)
    return result
