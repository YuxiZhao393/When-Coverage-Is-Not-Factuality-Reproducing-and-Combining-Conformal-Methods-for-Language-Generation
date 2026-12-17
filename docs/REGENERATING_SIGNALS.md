# Regenerating scoring signals

The standard reproduction uses the bundled signal caches. The optional commands below recover the scoring stages used in the study. New signals can change thresholds and measured results, so they are written to a working copy with the same frozen partitions and noise.

## Files and functions

| File | Role |
| --- | --- |
| scripts/prepare_data.py | Copies the input tree, imports the original Jiang/CF caches when supplied, constructs Part 4 pairs and response-wise STS indices, and realigns existing probabilities by text. |
| scripts/score_pairs.py | Runs STS/NLI for Part 4 or, with --conu, Part 1. conu_pairs constructs inputs and conu_matrices restores the matrices consumed by evaluation. |
| scripts/score_cf.py | Builds the 4o-mini request plan and writes confidence/support judgments for the fixed Part 4 claims. |
| src/conformal_study/cf_scoring.py | Contains the actual prompts, API transport/cache, JSONL parsing and score assembly. |

Each new function has a docstring. The original aggregation, clustering, calibration and evaluation functions remain the shared downstream implementation.

## Prepare inputs

Run from the repository root after the editable installation described in README.

```bash
python scripts/prepare_data.py --output outputs/rescored
```

Choose a new directory. This copies data and configs, reconstructs pairs from the text, and reindexes cached scores to match. It performs no model inference. Initially the working copy has the same scientific signals as the published inputs.

For an import from the original author files, optionally supply both Jiang JSON files in one folder and/or the official CF file.

```bash
python scripts/prepare_data.py --output outputs/imported \
  --jiang /path/to/jiang_cache \
  --official-cf /path/to/factscore_subclaims_with_scores.jsonl
```

Jiang filenames and pinned source URLs are in data/combination/sources.json. The parser reads the existing decomposition completions and selects the frozen 50 biographies. Reviewed labels are joined by entity and claim text from data/labels/claim_review.csv. The original 408-claim CF import preserves its own labels and partitions.

The prepared pairs are derived from the published texts. Existing scores are carried over by exact text keys. NLI pair order may change during reconstruction, with probabilities reordered alongside it.

## Run STS and NLI

Install optional model dependencies.

```bash
python -m pip install -e '.[inference]'
```

Part 4 uses question-prefixed STS from stsb-roberta-large and directional NLI from deberta-large-mnli.

```bash
python scripts/score_pairs.py --kind sts --output outputs/rescored
python scripts/score_pairs.py --kind nli --output outputs/rescored
```

Part 1 uses stsb-distilroberta-base. Its NLI branch retains the historical SAR input construction, including a literal separator between the two question-prefixed strings. Part 4 uses the tokenizer's premise/hypothesis pair interface.

```bash
python scripts/score_pairs.py --conu --kind sts --output outputs/rescored
python scripts/score_pairs.py --conu --kind nli --output outputs/rescored
```

All four commands default to CPU. Pass --device cuda on an allocated GPU node. --model accepts a local model directory or a Hugging Face identifier. Model identifiers may download weights.

Complete runs replace the corresponding working-copy signals, ready for evaluation. --limit 3 runs a small forward pass and saves separate probe outputs, leaving full signals available. Each run records its model, input count and elapsed time. Fresh framework/model outputs can differ from the frozen scores.

## CF / 4o-mini

Export the request plan for inspection.

```bash
python scripts/score_cf.py --output outputs/rescored --plan-only
```

The plan contains 50 confidence requests and 200 support requests. These operate on the existing 486 claims and four auxiliary responses. No correctness labels are included in the prompts.

To perform new API scoring, set AIGC_API_KEY in your shell, then run the following. This command makes billable requests.

```bash
python scripts/score_cf.py --output outputs/rescored --direct
```

The default endpoint is the school chat-completions service. --endpoint and --model can select another compatible service. --direct uses the campus route without environment proxies. The implementation uses Python's standard library.

Prompts reproduce the requests used in the fixed-claim 4o-mini baseline. Support judgments follow the original CF supports/contradicts/unrelated wording. Confidence scoring retains the original definition and our fixed-ID, numeric-range adaptation. The preserved auxiliary responses replace the original method's fresh sampling step.

Each successful reply is cached under outputs/rescored/cf_api_cache. Rerunning reuses identical requests. Parsed judgments replace data/combination/cf_judgments.json.gz after the full cohort completes. cf_usage.json records token usage and HTTP durations. Count entries with cache_hit=false when reporting the current run's network cost. A malformed reply reports its parsing error and can be inspected in the request cache.

## Recalibrate and evaluate

```bash
conformal-study --root outputs/rescored reproduce --experiment all --output outputs/rescored_results
conformal-study plot --output outputs/rescored_results
```

All methods recalibrate on the shared frozen partitions. Any stage you did not regenerate retains its cached signals from the initial copy.

The original QA candidates, labels, partitions and noise remain explicit inputs. These commands do not reconstruct the historical Mistral sampling/EOS-repair process or Jiang's full merge/rewrite pipeline. Historical timing records remain separately documented in results/reference/README.md.
