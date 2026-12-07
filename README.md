# When Coverage Is Not Factuality

**Reproducing and Combining Conformal Methods for Language Generation**

Yuxi Zhao*, Yangyixuan Zheng*, Yifei Song* · HKUST(GZ)
\* Equal contribution.

[Paper](paper/paper.pdf) · [Part 1–3 final report (中文)](reports/part1_part3/REPORT_zh.md) · [Part 4 final report (中文)](reports/part4/REPORT_zh.md) · [Protocols](docs/PROTOCOLS.md) · [Data and sources](data/README.md)

ConU asks whether an answer set contains **at least one acceptable answer**. Conformal Factuality asks whether **every retained claim is acceptable**. We reproduce their available computational cores, study reliability targets and calibration size, and transfer semantic response comparison into claim filtering.

The combination compares **CF / 4o-mini**, **STS frequency + CF**, **hard directional NLI + CF**, and **Jiang graph closeness + CP** on the same 50 biographies and five-response budget. The direct STS transfer loses objective content; NLI improves nonempty acceptability, while graph scoring retains more objective content with more abstention. No method dominates every usefulness measure.

## Quick start: actual CPU reproduction

Use Python 3.11. The default run uses the compact bundled semantic signals and published/local scoring judgments. It needs **no GPU, model download, API key, or network after installation**.

```bash
git clone https://github.com/YuxiZhao393/When-Coverage-Is-Not-Factuality-Reproducing-and-Combining-Conformal-Methods-for-Language-Generation.git
cd When-Coverage-Is-Not-Factuality-Reproducing-and-Combining-Conformal-Methods-for-Language-Generation
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e .
conformal-study reproduce --experiment all --output outputs/reproduction
conformal-study plot --output outputs/reproduction
```

`reproduce` recomputes candidate/claim scores, calibration thresholds, filtering and metrics from bundled upstream signals. These inputs include NLI probabilities, STS pair scores, CF confidence/support components, and graph edges. Published result snapshots are supplied under `results/reference/` for inspection; the experiment command does not read them or run a separate verification stage. Fresh model inference or API regeneration is a separate task.

Run only one setting with `--experiment conu`, `--experiment cf`, or `--experiment combination`. With an editable installation, `python -m conformal_study` is equivalent to `conformal-study`. Use `--root /path/to/clone` before the subcommand when selecting another repository copy.

## Outputs and paper map

[Saved results → paper tables and figures](results/reference/README.md). Table numbers refer to the bundled English PDF.

Saved detailed results include all raw claim scores, complete fixed-split predictions, repeated claim-retention counts and the report’s AUROC diagnostic. They support case analysis without rerunning the experiment.

| Paper result | Reproduction output |
| --- | --- |
| Table 1: seven ConU configurations | `conu_main.csv` (28 rows: seven × two targets × two populations) |
| Table 2: official CF reproduction | `cf_calibration.csv`, calibration size 25 |
| Table 3: CF calibration sizes | `cf_calibration.csv` (8 rows) |
| Table 4: main combination | `combination_main.csv` (8 rows) |
| Appendix: NLI/scoring ablations | `combination_ablations.csv` (10 rows) |
| Figures 2–4 | `figures/targets_and_selection.*`, `calibration_size.*`, `combination_utility.*` |
| Fixed 25-test outputs and repeated cases | `fixed_predictions.json`, `claim_retention.json`, `claim_evidence.json` |
| Full audit trail for this run | `config.json`, `run.json`, per-run CSVs and `TABLES.md` |

Main scientific figures/tables are regenerated from computed results. The architecture is a diagram rather than an experiment. Historical timing/API measurements and graph workload estimates are included under `results/reference/resources/`; they are **not regenerated measurements** and cannot be expected to match on another computer. See the [saved-results and paper map](results/reference/README.md) for table/figure correspondences and resource boundaries.

## Expected headline results

| Target | Method | Acceptable-all (%) | Retention (%) | Empty (%) | Y / prompt |
| --- | --- | ---: | ---: | ---: | ---: |
| 80% | CF / 4o-mini | 80.86 | 46.87 | 22.45 | 2.47 |
| 80% | STS + CF | 80.74 | 27.89 | 17.93 | 1.26 |
| 80% | NLI + CF | 81.18 | 26.56 | 15.04 | 1.52 |
| 80% | Graph + CP | 80.58 | 55.82 | 18.90 | 2.73 |
| 90% | CF / 4o-mini | 92.23 | 17.35 | 45.69 | 1.25 |
| 90% | STS + CF | 92.24 | 10.30 | 45.42 | 0.47 |
| 90% | NLI + CF | 92.42 | 13.71 | 32.93 | 0.88 |
| 90% | Graph + CP | 92.44 | 26.46 | 61.24 | 1.39 |

Values are means over 1,000 **paired, reused 25/25 partitions**, not independent new datasets. Empty responses satisfy acceptable-all and remain in the denominator. Y/S are acceptable; Y alone counts supported objective content. See [metric definitions](docs/PROTOCOLS.md).

## Repository layout

```text
src/conformal_study/   scientific scoring, calibration, evaluation, CLI and plotting
configs/              frozen paper protocol
data/                 compact raw signals, responses, splits, labels and provenance
results/reference/    saved paper results, table/figure map and resource records
reports/              final Markdown reports with referenced figures and evidence
paper/                English paper
scripts/              optional new STS/NLI scoring
docs/                 scientific protocols and method attribution
```

The final reports preserve research explanations, including some historical diagnostics outside the seven retained ConU configurations in the default release. Workspace references and historical commands inside those reports are archival; use the commands in this README for this standalone release.

## Scope and attribution

This release reproduces the **cached scientific stages**, not unpublished generations or a fresh GPT-4 end-to-end run. The ConU demo and paper-form scores retain separate frequency/quantile conventions. Restored ConU tests reuse eligible calibration and are not an unconditional coverage guarantee. The 408-claim official CF cache and 486-claim combination are separate datasets. Graph scoring preserves original GPT support edges and main-response participation; it is not a pure structure-only ablation or the full Jiang UAD pipeline.

The label review is retrospective, evidence-based and nonblind; independent human adjudication is not claimed. Legacy EOS/beam limitations are documented, and no paper UQ headline replication is asserted. [Sources and adaptations](docs/PROVENANCE.md) credit ConU, CF, Jiang and fine-grained scoring work.

The MIT license covers our release code. Third-party text/data and model outputs retain their original terms; see [third-party notices](THIRD_PARTY_NOTICES.md). No model weights, virtual environments, credentials or private API configurations are distributed.

## Citation

For this course study use `CITATION.cff`; please also cite the original ConU, Conformal Factuality and Jiang papers when using their components. This project does not claim a new conformal theorem or a previously published conference acceptance.

## Optional new matcher inference

The source for explicit new STS/NLI forward passes is `scripts/score_pairs.py`. It is separate from cached reproduction. Install optional dependencies with `python -m pip install -e '.[inference]'`; inspect arguments with `python scripts/score_pairs.py --help`. A model identifier may download weights; a local model path avoids that. The script writes to a new output directory and never overwrites published signals. New package/device versions can change floating-point scores, so a fresh scoring run does not promise the frozen results bit for bit. No fresh API scoring or generation is required or silently performed by this release.
