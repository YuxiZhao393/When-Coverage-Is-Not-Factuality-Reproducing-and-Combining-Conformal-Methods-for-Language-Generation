# Saved results and paper map

These are saved results from the study. They are provided for inspecting the reported numbers and cases; the current experiment commands do not load them to compute outputs or run a separate verification stage. New calculations are written under `outputs/`, including all per-claim scores and retention decisions.

Table and figure numbers below refer to the bundled [English paper](../../paper/paper.pdf), not the Chinese reports. CSV `alpha=0.1/0.2` corresponds to reliability target `0.9/0.8`. Rates in CSVs are fractions; the paper displays percentages.

| Saved file | Paper location | Rows or interpretation |
| --- | --- | --- |
| [conu_main.csv](conu_main.csv) | Table 1; Figure 2(a,c) | Seven configurations, two targets, eligible/restored populations. Eligible rows supply the main metrics; unfiltered rows supply restored coverage. |
| [cf_calibration.csv](cf_calibration.csv) | Tables 2–3; Figure 2(b) | Table 2 uses calibration size 25 at both targets; Table 3 uses target 0.9 across sizes. |
| [conu_calibration.csv](conu_calibration.csv) | Figure 3 | Calibration-size means and SD on fixed tests. |
| [combination_main.csv](combination_main.csv) | Table 4; Figure 4 | Four Part 4 main methods at both targets. |
| [combination_ablations.csv](combination_ablations.csv) | Table 7 | Five supplementary configurations at both targets. |
| [case_reference.json](case_reference.json) | Table 8 | Raw claim scores and retention counts conditional on the entity being tested. |
| [quality_cost.json](quality_cost.json) | Table 5 | Historical quality/cost summary with distinct measured and estimated boundaries. |

Table 6 describes reused components and adaptations; see [method provenance](../../docs/PROVENANCE.md), rather than a result CSV.

## Resource records

| Record | Paper location | Meaning |
| --- | --- | --- |
| [final_API_steps.json](resources/final_API_steps.json) | Efficiency text; Table 5 | Successful CF confidence/support requests, token usage and summed HTTP durations. |
| [step_benchmark.json](resources/step_benchmark.json) | Tables 9–10 | Historical main CPU stages and their measurement scope. |
| [small_step_benchmark.json](resources/small_step_benchmark.json) | Tables 9–10 | Supplementary aggregation, calibration and filtering measurements. |
| [index_step_benchmark.json](resources/index_step_benchmark.json) | Table 10 shared indexing | Pair-index preparation measurements. |
| [jiang_estimate.json](resources/jiang_estimate.json) | Table 11; efficiency text | No-graph-cache workload and explicit latency scenarios. |

Historical timings are not measurements of a new reproduction run. Its current environment and total wall time are saved to `outputs/.../run.json`. Graph centrality time excludes LLM graph construction; the 139-minute construction scenario is an estimate under stated latency assumptions. Provider GPU time and unavailable upstream generation/memory costs are not zero. Shared NLI work includes development/appendix needs and is not a per-method dedicated inference benchmark.
