# Scientific protocols

## ConU

The semantic correctness oracle is question-prefixed DistilRoBERTa STS >= 0.7. Eligibility is established before calibration/test splitting. Main evaluation uses 243 calibration questions and 2,432 eligible tests; restored tests include 275 missing-answer pools, giving 2,707. Restored results retain eligible calibration and are an audit, not an unconditional guarantee.

The demo normalizes neighbor counts over candidate positions. The full variants use semantic cluster frequency and a frequency-weighted continuous similarity term with lambda 0.5. Frequency-only variants use 1 minus cluster frequency. STS greedy, SAR-reference non-contradiction, and strict complete-link mutual entailment are explicit alternatives. The legacy STS full branch preserves its original directional representative comparison. The candidate with maximum reference similarity supplies each calibration score, not the minimum uncertainty among acceptable candidates.

The paper-form rank is ceil((n+1) target). The released demo uses NumPy's higher-quantile convention at k/n and may select the next rank. Both conventions are preserved and tested. Prediction accepts uncertainty <= threshold. Raw APSS counts positions, unique-text APSS deduplicates strings after selection, and empty sets fail coverage.

The calibration-size study uses the exact 200 frozen nested permutations, sizes 25/50/100/243, common across methods/targets. Tests are fixed and unused calibration IDs never enter test.

## Official CF

The 50 responses / 408 claims retain original Y/S/N/U labels and noise. Confidence and frequency are recombined, followed by response-level maximum-bad-claim calibration. Repeated 25/25 partitions match the historical RNG result; nested sizes 10/15/20/25 use each partition's same 25 tests. The published report's main values correspond to calibration size 25.

## Combination

One main and four auxiliary responses per biography; only main claims are filtered. The original fixed partition supplies illustrative complete outputs. Partition index 0 is that fixed split; indices 1–1000 supply repeated summary means/SD. A biography's claims never cross calibration and test within a partition. All methods/targets share IDs and frozen perturbations.

- CF combines confidence plus four support/contradiction/unrelated judgments. It uses original noise units.
- STS uses the greatest auxiliary-claim similarity in each response at threshold 0.7, at most one vote per response.
- Hard NLI votes when at least one auxiliary claim predicts entailment by argmax, not p(entailment)>0.5.
- The graph retains original five-response support edges, including main-response participation; NetworkX's standard normalized closeness is recomputed.
- Matched entailment averages response-wise maximum entailment probability. Net support takes maximum clipped entailment-minus-contradiction per response. Whole-response and mutual-entailment variants are supplementary.

For every method a calibration response contributes its highest perturbed N/U score, or the low sentinel when none exists. Retain scores >= the separately calibrated threshold. CF noise is original; other methods use noise/4. This preserves historical count-to-frequency scaling. Perturbations are not redrawn per partition.

## Metrics and statistics

Acceptable-all includes empty outputs. Micro retention is total retained / total original claims. Empty rate counts no retained claims. Nonempty-and-acceptable joint success equals acceptable-all minus empty rate; its denominator remains all test biographies. Y/prompt counts retained Y claims per test biography, not unique relevant facts. Conditional nonempty acceptability and retained precision are undefined for all-empty splits and are not filled with zero or one.

Each partition is evaluated first. Means and sample SD use defined per-partition values; 1,000 overlapping partitions are not 1,000 independent datasets. The frozen-cache study is exploratory, with retrospective exposure and label-review limitations. No new theoretical guarantee is asserted.
