# Data and signal caches

Three distinct datasets are deliberately kept separate.

| Directory | Formal data | Inputs included |
| --- | --- | --- |
| `conu/` | 3,000 cached QA pools; 2,950 main-scope questions | Sampled text, STS matrices/reference scores, NLI relation matrices, frozen calibration/test IDs and nested calibration permutations |
| `cf_official/` | 50 biographies / 408 original claims | Confidence and frequency components, original labels and noise, 1,000 historical partitions |
| `combination/` | 50 biographies / 486 main claims | One main + four auxiliary responses, decompositions, STS pair signals, NLI probabilities, CF confidence/support judgments, original graph edges, fixed noise and partitions |
| `labels/` | 486 reviewed claims | Original and evidence-reviewed labels, reasons and source records |

`conu` contains all 3,000 rows to retain input indexing and historical development exclusion; official main split IDs select 2,950. Its 243 calibration questions and 2,432 eligible/2,707 restored tests are explicit. For the combination, only the formal 50 biographies are exported; five development biographies are not evaluated. Matcher pair arrays are reduced to the pairs needed by these 50 biographies, with STS locations remapped without changing score values.

JSON is gzip-compressed for Git; NumPy inputs contain no pickled objects. No credentials, API headers, provider response IDs, model weights, original private configuration or user home directories are required.

## Source ownership

- TriviaQA question/reference material originates from [TriviaQA](https://github.com/mandarjoshi90/triviaqa). Mistral responses and semantic signals are the project's frozen reproduction outputs.
- The 408-claim dataset is derived from the [official CF cache](https://github.com/tatsu-lab/conformal-factual-lm).
- Combination responses, decompositions and graph support judgments derive from [Jiang's author cache](https://github.com/jiangjmj/Graph-based-Uncertainty). We select and normalize the formal subset; this is not newly generated text.
- The project's CF / 4o-mini judgments and STS/NLI signals are actual prior scoring outputs, not simulated scores.

These payloads are credited research caches, not a newly licensed benchmark. The repository's software MIT license does not relicense upstream question/claim text or generated outputs. Original terms and attribution remain applicable. See `../THIRD_PARTY_NOTICES.md`.

## Labels

The combination label policy is Y/S acceptable versus N/U unacceptable. Y counts supported objective content; S is subjective; U is not disproved. The retrospective nonblind review is used consistently in calibration and evaluation, with its limitations retained. The official 408-claim dataset keeps its own original labels. Do not replace either file silently or compare metrics across incompatible label versions.

## Which experiment uses the combination files?

All files in `combination/` belong to the Part 4 comparison on 50 biographies and 486 main claims, including its appendix ablations. They are separate from Part 1–3 ConU inputs (`conu/`) and the original 408-claim CF experiment (`cf_official/`).

- `responses.json.gz`: shared main/auxiliary responses and claims, plus labels used in calibration/evaluation.
- `partitions.json.gz`: fixed illustrative 25/25 split at index 0 and 1,000 paired 25/25 partitions for summary statistics.
- `split.json`: development identities and fixed calibration/test identities, kept as the split record.
- `noise.json`: fixed claim-wise tie-breaking perturbations used by all Part 4 scoring methods during calibration and filtering. CF uses the original units; the other scorers use noise/4.
- `sources.json`: pinned author-cache URLs and original-file checksums for the Jiang responses/decompositions and graph. This records provenance and is not an input read by the scoring loop.
- `sts_pairs.json.gz`, `sts_scores.npz`, `sts_locations.json.gz`: respectively the texts compared, their model scores, and their grouping by main claim and auxiliary response. The STS fusion uses response-wise maxima from these groups.
- `cf_judgments.json.gz`: confidence and four support judgments for the CF/4o-mini baseline.
- `graphs.json.gz`: original five-response support graph for Jiang closeness.
- `nli_pairs.json.gz` and `nli_probabilities.npz`: directed text pairs and C/N/E probabilities shared by the NLI, Matched and net-support scorers.

ConU does not add this perturbation. The original CF experiment uses its own cached `noise` values inside `cf_official/claims.json.gz`. In the CF author code, `src/calibrate_thresh.py::add_scores` adds Gaussian noise with standard deviation 0.001 to break ties; our frozen values preserve the existing experiments rather than drawing new perturbations on every partition.
