# Saved results and paper map

These are saved results from the study. They are provided for inspecting the reported numbers and cases; the current experiment commands do not load them to compute outputs or run a separate verification stage. New calculations are written under `outputs/`, including all per-claim scores and retention decisions.

Table and figure numbers below refer to the bundled [English paper](../../paper/paper.pdf), with the latest author-contribution and CPU-timing updates. CSV `alpha=0.1/0.2` corresponds to reliability target `0.9/0.8`. Rates in CSVs are fractions; the paper displays percentages.

| Saved file | Paper location | Rows or interpretation |
| --- | --- | --- |
| [conu_main.csv](conu_main.csv) | Table 1; Figure 2(a,c) | Seven configurations, two targets, eligible/restored populations. Eligible rows supply the main metrics; unfiltered rows supply restored coverage. |
| [cf_calibration.csv](cf_calibration.csv) | Tables 2–3; Figure 2(b) | Table 2 uses calibration size 25 at both targets; Table 3 uses target 0.9 across sizes. |
| [conu_calibration.csv](conu_calibration.csv) | Figure 3 | Calibration-size means and SD on fixed tests. |
| [combination_main.csv](combination_main.csv) | Table 4; Figure 4 | Four Part 4 main methods at both targets. |
| [combination_ablations.csv](combination_ablations.csv) | Table 7 | Five supplementary configurations at both targets. |
| [case_reference.json](case_reference.json) | Table 8 | Raw claim scores and retention counts conditional on the entity being tested. |
| [quality_cost.json](quality_cost.json) | Table 5 | Quality/cost summary; STS and hard NLI use the matched 32-CPU measurements. |
| [claim_scores.json.gz](claim_scores.json.gz) | Detailed support for Tables 4 and 7 | Raw scores before perturbation/calibration: eight scorers × 486 main claims. |
| [fixed_predictions.json.gz](fixed_predictions.json.gz) | Illustrative complete outputs | Claim text, label, raw/perturbed score, threshold and retention for the fixed 25-test split at both targets; separate from the 1,000-partition means. |
| [claim_retention.json.gz](claim_retention.json.gz) | Table 8 and all-claim case analysis | Per-entity test counts and per-claim retention counts over the repeated partitions, for every scorer and target. |
| [claim_ranking.csv](claim_ranking.csv) | Supplementary diagnostic | AUROC from unperturbed scores: Y/S vs N/U (486 claims), and Y vs N (233 claims; S/U excluded). |

Claim-score arrays and retention-count arrays use each entity’s claim order in `data/combination/responses.json.gz`. Conditional claim retention is `kept[j] / tested`, not `kept[j] / 1000`. Scores have different units across methods and should not be ranked directly against each other.

Table 6 describes reused components and adaptations; see [method provenance](../../docs/PROVENANCE.md), rather than a result CSV.

## Resource records

| Record | Paper location | Meaning |
| --- | --- | --- |
| [fair_cpu32_summary.json](resources/fair_cpu32_summary.json) | Table 5; efficiency text | One run each of STS and hard NLI on the same node and 32 CPUs, using 18,029 pairs and a common scoring scope; all final claim scores match. |
| [final_API_steps.json](resources/final_API_steps.json) | Efficiency text; Table 5 | Successful CF confidence/support requests, token usage and summed HTTP durations. |
| [step_benchmark.json](resources/step_benchmark.json) | Tables 9–10 | Historical main CPU stages and their measurement scope. |
| [small_step_benchmark.json](resources/small_step_benchmark.json) | Tables 9–10 | Supplementary aggregation, calibration and filtering measurements. |
| [index_step_benchmark.json](resources/index_step_benchmark.json) | Table 10 shared indexing | Pair-index preparation measurements. |
| [jiang_estimate.json](resources/jiang_estimate.json) | Table 11; efficiency text | No-graph-cache workload and explicit latency scenarios. |

Historical timings are not measurements of a new reproduction run. Its current environment and total wall time are saved to `outputs/.../run.json`. Graph centrality time excludes LLM graph construction; the 139-minute construction scenario is an estimate under stated latency assumptions. Provider GPU time and unavailable upstream generation/memory costs are not zero. The matched STS/NLI measurements cover only the formal 50-biography cohort and 18,029 single-direction pairs; they replace the earlier shared inference costs in Table 5. CF remains a remote API measurement and Graph rebuild remains an estimate.
