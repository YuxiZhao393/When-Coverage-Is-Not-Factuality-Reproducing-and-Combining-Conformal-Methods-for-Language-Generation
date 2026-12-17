# Source and adaptation boundaries

| Component | Source | This release |
| --- | --- | --- |
| ConU | [paper](https://aclanthology.org/2024.findings-emnlp.404/), [repository](https://github.com/Zhiyuan-GG/Conformal-Uncertainty-Criterion) | Preserves released demo score/quantile; separately labels paper-form clustering and scoring choices |
| Conformal Factuality | [paper](https://proceedings.mlr.press/v235/mohri24a.html), [repository](https://github.com/tatsu-lab/conformal-factual-lm) | Reimplements verified mathematical core in portable code; recombines actual confidence/frequency judgments; separate original-cache and 4o-mini adaptation |
| Jiang graph | [paper](https://arxiv.org/abs/2410.20783), [repository](https://github.com/jiangjmj/Graph-based-Uncertainty) | Released responses/decompositions/edges, recomputed NetworkX closeness, common CF calibration; no full UAD rewrite |
| Fine-grained matched scoring | [paper](https://arxiv.org/abs/2602.17431), [UQLM](https://github.com/cvs-health/uqlm) | Local maximum-probability aggregation reproduces prior official-function-validated outputs; same claim units and NLI cache |
| Net support | [C-MoA v2](https://arxiv.org/abs/2609.25959v2) | Adapts formula to same-model samples and common CF; not the original heterogeneous-agent system |

The research workspace previously executed pinned upstream functions for numerical parity. This standalone package extracts our existing scoring/clustering functions and provides a small portable evaluation implementation. The research-stage implementation was compared with independently frozen results, including per-claim scores. The current package writes new results directly; saved paper results are supplied for inspection, without a separate automatic verification stage. It does not execute every upstream repository in its default run.

The semantic-score inputs are actual precomputed model outputs. No synthetic values substitute for reported measurements. Cache sources, the three dataset boundaries and the label policy are described in [data/README.md](../data/README.md); upstream method links and reuse/adaptation boundaries are listed above.

The exact Jiang author-cache file URLs and checksums are preserved in [data/combination/sources.json](../data/combination/sources.json). The normalized 50-biography subset and the original graph participation conventions remain as described above.

The optional [signal generation commands](REGENERATING_SIGNALS.md) restore the study's input preparation and scoring stages. Their CF support wording follows the pinned author source, while confidence scoring retains the fixed-claim adaptation used in the 4o-mini experiment. Jiang decomposition parsing follows the author cache format. Full author repositories are not required for these portable commands.
