# Third-party notices

The release's MIT license applies to our code and does not grant new rights over third-party data, publications or model outputs. External packages retain their own licenses. No third-party model weights or complete upstream source trees are bundled.

Credited upstream projects: [ConU](https://github.com/Zhiyuan-GG/Conformal-Uncertainty-Criterion), [Conformal Factuality](https://github.com/tatsu-lab/conformal-factual-lm), [Graph-based Uncertainty](https://github.com/jiangjmj/Graph-based-Uncertainty), [UQLM](https://github.com/cvs-health/uqlm), and [TriviaQA](https://github.com/mandarjoshi90/triviaqa). The [data documentation](data/README.md) and [method provenance](docs/PROVENANCE.md) describe cache origins and adaptations.

UQLM is distributed under Apache-2.0 upstream. This release expresses the credited aggregation formulas locally; it does not copy UQLM's package tree. NetworkX provides the standard graph centrality computation. Other upstream source licensing is not replaced or inferred by our software license. Publications and derived research caches preserve attribution to their creators.

The optional CF scoring code includes the original confidence definition and support-scoring prompt wording from Conformal Factuality's sayless.py at revision 6022b4c90c6580f524f123b0cb97bbb61ab621d1. Our fixed-claim confidence prompt adds IDs and an explicit numeric range. The Jiang cache parser follows the original BreakdownProcessor format. These source excerpts and adaptations retain their upstream attribution.
