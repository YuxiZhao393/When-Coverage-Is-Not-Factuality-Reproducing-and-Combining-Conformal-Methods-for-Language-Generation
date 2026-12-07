"""The retained paper experiments, rebuilt from inputs rather than summary CSVs."""

import numpy as np
from .io import read, save, csv_write
from .calibration import quantile, response_error_score, check_partition
from .clustering import greedy_partition, sar_reference_partition, strict_partition
from .scoring import demo_candidate_score, paper_conu_candidate_score
from .claim_scoring import compute as compute_claim_scores, MAIN
from .metrics import answer_set_metrics, claim_metrics, summarize, CLAIM_METRICS

VARIANTS = [
    "demo_normalized",
    "legacy_paper_supplement",
    "cluster_frequency_only_legacy",
    "paper_full_SAR",
    "paper_frequency_SAR",
    "paper_full_strict_qa",
    "paper_frequency_strict_qa",
]


def conu_scores(rows, signals):
    """Build seven candidate-score matrices from cached semantic signals.

    rows 的顺序与 signals 的第一个维度一致；每题有 M=10 个候选。
    输出 scores[配置] 的形状为题数×M。demo、频率与完整式分别计算，
    而不是从最终结果CSV倒推。legacy完整STS保留单向代表比较；频率分支保留
    原双向贪心定义，当前对称缓存下两者分组一致。正确性参照不参与这些分数。
    """
    out = {v: [] for v in VARIANTS}
    for i, row in enumerate(rows):
        matrix = signals["sts"][i]
        # The legacy STS branch tests the new member against the representative
        # in one direction, matching the original local paper-form experiment.
        legacy = []
        for j in range(len(matrix)):
            group = next((g for g in legacy if matrix[j, g[0]] >= 0.7), None)
            if group is None:
                legacy.append([j])
            else:
                group.append(j)
        groups = dict(
            legacy=legacy,
            sts=greedy_partition(matrix >= 0.7),
            sar=sar_reference_partition(row["sampled"], signals["noncontradiction"][i]),
            strict=strict_partition(row["sampled"], signals["entailment"][i]),
        )
        out["demo_normalized"].append(demo_candidate_score(matrix))
        for v in VARIANTS[1:]:
            group_kind = (
                "legacy"
                if v == "legacy_paper_supplement"
                else "sar"
                if "SAR" in v
                else "strict"
                if "strict_qa" in v
                else "sts"
            )
            g = groups[group_kind]
            out[v].append(
                paper_conu_candidate_score(matrix, g, frequency_only="frequency" in v)
            )
    return {v: np.asarray(values) for v, values in out.items()}


def conu(root, output, config):
    """Run answer-set reproduction and nested calibration-size experiments.

    输入为仓库根路径、输出目录和 paper.json 配置。读取3000题，但正式评价由
    冻结ID限定：243校准、2432筛后测试、2707恢复测试。校准取与GT最相似候选
    的 U，不是合格候选里最小 U。不同规模共用200个嵌套排列、固定测试ID。
    输出28行主结果、22400次子集评价和汇总；分数来自矩阵重算，未读取reference。
    """
    rows = read(root / "data/conu/responses.json.gz")
    with np.load(root / "data/conu/semantic_signals.npz", allow_pickle=False) as z:
        signals = {k: z[k].copy() for k in z.files}
    splits = read(root / "data/conu/splits.json")
    index = {r["id"]: i for i, r in enumerate(rows)}
    cal, test, restored = [
        np.asarray([index[k] for k in splits[name]])
        for name in (
            "calibration_pool_ids",
            "fixed_test_ids",
            "fixed_restored_test_ids",
        )
    ]
    assert len(rows) == 3000 and (len(cal), len(test), len(restored)) == (
        243,
        2432,
        2707,
    )
    assert not set(cal) & set(restored)
    scores = conu_scores(rows, signals)
    refs = signals["reference"]
    stats = {}
    for v, s in scores.items():
        unique = np.full_like(s, np.inf)
        for i, row in enumerate(rows):
            for text in dict.fromkeys(row["sampled"]):
                positions = [j for j, t in enumerate(row["sampled"]) if t == text]
                # 同一文本任一采样位置被保留就计一次，故取重复组最小U。
                unique[i, positions[0]] = min(s[i, positions])
        stats[v] = unique

    def metrics(v, ids, q):
        """Evaluate a particular ConU configuration on selected test IDs.

        闭包复用已计算的候选分数、参照与去重辅助数组；仅按给定 q 选集。
        题目是否 covered 由“保留且合格”的交集决定，不能仅靠是否非空判断。
        """
        return answer_set_metrics(scores[v][ids], refs[ids], stats[v][ids], q)

    main, runs = [], []
    # 参考答案的argmax仅用于校准行；测试标签不参与阈值选择。
    for v in config["conu_variants"]:
        for target in config["targets"]:
            q = quantile(
                scores[v][cal, refs[cal].argmax(1)],
                target,
                "demo" if v == "demo_normalized" else "paper",
            )
            for population, ids in [("eligible", test), ("unfiltered", restored)]:
                main.append(
                    dict(
                        variant=v,
                        oracle="stsb_qa",
                        population=population,
                        alpha=round(1 - target, 1),
                        n_calibration=len(cal),
                        threshold=q,
                        **metrics(v, ids, q),
                    )
                )
    for trial, perm in enumerate(splits["nested_permutations"]):
        for n in config["conu_calibration_sizes"]:
            selected = np.asarray([index[k] for k in perm[:n]])
            assert not set(selected) & set(restored)
            for v in config["conu_variants"]:
                for target in config["targets"]:
                    q = quantile(
                        scores[v][selected, refs[selected].argmax(1)],
                        target,
                        "demo" if v == "demo_normalized" else "paper",
                    )
                    for population, ids in [
                        ("eligible", test),
                        ("unfiltered", restored),
                    ]:
                        runs.append(
                            dict(
                                trial=trial,
                                n_calibration=n,
                                variant=v,
                                alpha=round(1 - target, 1),
                                population=population,
                                threshold=q,
                                **metrics(v, ids, q),
                            )
                        )
    csv_write(output / "conu_main.csv", main)
    csv_write(output / "conu_calibration_runs.csv", runs)
    fields = [
        "coverage",
        "raw_apss",
        "unique_text_apss",
        "empty_rate",
        "all_positions_rate",
        "threshold",
    ]
    csv_write(
        output / "conu_calibration.csv",
        summarize(runs, ["n_calibration", "variant", "alpha", "population"], fields),
    )
    save(
        output / "conu_protocol.json",
        dict(
            n_questions=2950,
            n_excluded=275,
            calibration=len(cal),
            eligible_tests=len(test),
            restored_tests=len(restored),
            correctness_oracle="STS-QA >= 0.7",
            restored_is_unconditional_guarantee=False,
            scoring_from_semantic_inputs=True,
        ),
    )
    print(
        "ConU: recomputed scores, 28 main rows and",
        len(runs),
        "calibration evaluations.",
        flush=True,
    )


def cf_official(root, output, config):
    """Recompute the separate 408-claim official-CF experiment.

    逐条组合原缓存 confidence+frequency+noise，以最高分N/U形成题级校准分数。
    每次25/25划分内取10/15/20/25的嵌套校准前缀，测试25篇固定。
    输出8000次评价及8行汇总；没有调用GPT重新生成、拆分或评分。
    这不是Part4的486声明数据，标签也保持官方原版本。
    """
    entries = read(root / "data/cf_official/claims.json.gz")
    rows = {r["id"]: r for r in entries}
    parts = read(root / "data/cf_official/partitions.json.gz")
    scores = {
        key: np.asarray(
            [c["confidence"] + c["frequency"] + c["noise"] for c in r["claims"]]
        )
        for key, r in rows.items()
    }
    maxima = {
        key: response_error_score(scores[key], [c["label"] for c in r["claims"]])
        for key, r in rows.items()
    }
    runs = []
    for trial, part in enumerate(parts):
        check_partition(part, rows)
        for n in config["cf_calibration_sizes"]:
            cal = part["calibration"][:n]
            for target in config["targets"]:
                q = quantile([maxima[k] for k in cal], target)
                metrics, _ = claim_metrics(part["test"], rows, scores, q)
                runs.append(
                    dict(
                        trial=trial,
                        n_calibration=n,
                        alpha=round(1 - target, 1),
                        **metrics,
                    )
                )
    csv_write(output / "cf_calibration_runs.csv", runs)
    csv_write(
        output / "cf_calibration.csv",
        summarize(
            runs,
            ["n_calibration", "alpha"],
            ["all_correct_rate", "retention_micro", "empty_rate", "threshold"],
        ),
    )
    save(
        output / "cf_protocol.json",
        dict(
            biographies=50,
            claims=sum(len(r["claims"]) for r in rows.values()),
            label_policy=["Y", "S"],
            partitions=1000,
            score_components_recombined=True,
        ),
    )
    print(
        "Official CF: recomputed", len(runs), "evaluations on 408 claims.", flush=True
    )


def combination(root, output, config):
    """Compare main and appendix scorers on paired biography partitions.

    先从缓存信号重算分数，再统一叠加冻结噪声并分别校准；CF使用原单位，
    其他方法使用noise/4，不能每次重新抽噪声。partition[0]用于固定案例，
    partition[1:]的1000轮才进入均值和SD；同人物的声明不跨cal/test。
    除主表/消融汇总外，还保存逐轮阈值、固定输出、逐声明保留次数与匹配证据，
    
    """
    base = root / "data/combination"
    rows = read(base / "responses.json.gz")
    scores, evidence = compute_claim_scores(root)
    parts = read(base / "partitions.json.gz")
    noise = read(base / "noise.json")
    methods = list(dict.fromkeys(config["main_methods"] + config["ablation_methods"]))
    repeated, fixed, predictions, retention = [], [], {}, {}
    for method in methods:
        perturbed = {
            k: np.asarray(scores[method][k])
            + np.asarray(noise[k]) / (1 if method == MAIN[0] else 4)
            for k in rows
        }
        maxima = {
            k: response_error_score(perturbed[k], [c["label"] for c in row["claims"]])
            for k, row in rows.items()
        }
        for target in config["targets"]:
            counts = {
                k: dict(tested=0, kept=np.zeros(len(row["claims"]), dtype=int))
                for k, row in rows.items()
            }
            for repetition, part in enumerate(parts):
                check_partition(part, rows)
                q = quantile([maxima[k] for k in part["calibration"]], target)
                values, selections = claim_metrics(part["test"], rows, perturbed, q)
                item = dict(
                    method=method, target=target, repetition=repetition, **values
                )
                # 第0项是固定案例划分；只用1..1000计算主表均值/SD。
                if repetition:
                    repeated.append(item)
                    for k in part["test"]:
                        counts[k]["tested"] += 1
                        counts[k]["kept"] += selections[k]
                else:
                    fixed.append(item)
                    predictions[f"{method}__{target}"] = {
                        k: [
                            dict(
                                text=c["text"],
                                label=c["label"],
                                raw_score=float(scores[method][k][j]),
                                score=float(perturbed[k][j]),
                                threshold=q,
                                retained=bool(selections[k][j]),
                            )
                            for j, c in enumerate(rows[k]["claims"])
                        ]
                        for k in part["test"]
                    }
            retention[f"{method}__{target}"] = {
                k: dict(tested=x["tested"], kept=x["kept"].tolist())
                for k, x in counts.items()
            }
        print("Combination:", method, flush=True)
    summary = summarize(repeated, ["method", "target"], CLAIM_METRICS)
    csv_write(
        output / "combination_main.csv",
        [r for r in summary if r["method"] in config["main_methods"]],
    )
    csv_write(
        output / "combination_ablations.csv",
        [r for r in summary if r["method"] in config["ablation_methods"]],
    )
    csv_write(output / "combination_runs.csv", repeated)
    csv_write(output / "combination_fixed.csv", fixed)
    save(output / "claim_scores.json", scores)
    save(output / "claim_evidence.json", evidence)
    save(output / "fixed_predictions.json", predictions)
    save(output / "claim_retention.json", retention)
    save(
        output / "combination_protocol.json",
        dict(
            biographies=50,
            claims=486,
            auxiliary_claims=1991,
            response_budget=5,
            repeated_partitions=1000,
            noise_frozen=True,
            graph_includes_main_response=True,
            score_computation_uses_correctness_labels=False,
        ),
    )
