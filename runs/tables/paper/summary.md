# Paper analysis from runs

28 experiment groups × 5 matched training seeds. Means and sample standard deviations; BACE uses `test`, odor uses `test_common` (567 molecules).

## BACE

| Backbone | Control AUC | SLA AUC | Paired Δ | Positive seeds |
|---|---:|---:|---:|---:|
| ChiENN+E/Z | 0.8836 ± 0.0136 | 0.9057 ± 0.0099 | +0.0221 | 5/5 |
| MolKGNN | 0.8558 ± 0.0182 | 0.8806 ± 0.0113 | +0.0248 | 5/5 |
| D-MPNN | 0.8787 ± 0.0239 | 0.9140 ± 0.0069 | +0.0353 | 5/5 |
| FP-RF | 0.9250 ± 0.0028 | 0.9315 ± 0.0041 | +0.0065 | 5/5 |

## BACE stereoisomer diagnostic

| Model | Pair accuracy | Ties | Mean absolute prediction gap |
|---|---:|---:|---:|
| Blind D-MPNN | 0.500 ± 0.000 | 1.00 | 0.000000 |
| Stereo control | 0.320 ± 0.110 | 0.00 | 0.075916 |
| SLA | 0.720 ± 0.179 | 0.00 | 0.070436 |

## BACE configuration drop

| Drop (%) | Control AUC | SLA AUC | AUC Δ | Control pair | SLA pair |
|---|---:|---:|---:|---:|---:|
| 0 | 0.8787 | 0.9140 | +0.0353 | 0.320 | 0.720 |
| 15 | 0.8739 | 0.9104 | +0.0365 | 0.320 | 0.800 |
| 30 | 0.8745 | 0.9105 | +0.0360 | 0.280 | 0.480 |
| 45 | 0.8756 | 0.9136 | +0.0380 | 0.460 | 0.560 |
| 60 | 0.8883 | 0.9118 | +0.0236 | 0.260 | 0.640 |
| 75 | 0.8862 | 0.9075 | +0.0213 | 0.280 | 0.560 |
| 90 | 0.8616 | 0.9091 | +0.0475 | 0.360 | 0.520 |

## Odor: paired effects by backbone

| Backbone | Metric | Control | SLA | Paired Δ | Positive seeds |
|---|---|---:|---:|---:|---:|
| ChiENN | pair_accuracy | 0.497000 | 0.524500 | +0.027500 | 4/5 |
| ChiENN | macro_auc | 0.842857 | 0.843907 | +0.001050 | 3/5 |
| ChiENN | macro_ap | 0.451545 | 0.444149 | -0.007395 | 2/5 |
| ChiENN | jaccard | 0.354489 | 0.362334 | +0.007845 | 4/5 |
| ChiENN | specified_jaccard | 0.368653 | 0.368616 | -0.000037 | 2/5 |
| ChiENN | achiral_jaccard | 0.333274 | 0.352926 | +0.019652 | 5/5 |
| ChiENN | specified_macro_auc | 0.818988 | 0.820284 | +0.001297 | 2/5 |
| ChiENN | achiral_macro_auc | 0.838375 | 0.837883 | -0.000492 | 3/5 |
| D-MPNN | pair_accuracy | 0.489500 | 0.509500 | +0.020000 | 4/5 |
| D-MPNN | macro_auc | 0.850379 | 0.850463 | +0.000084 | 3/5 |
| D-MPNN | macro_ap | 0.459668 | 0.465970 | +0.006302 | 5/5 |
| D-MPNN | jaccard | 0.361245 | 0.384541 | +0.023296 | 5/5 |
| D-MPNN | specified_jaccard | 0.384206 | 0.409412 | +0.025206 | 4/5 |
| D-MPNN | achiral_jaccard | 0.326855 | 0.347289 | +0.020434 | 5/5 |
| D-MPNN | specified_macro_auc | 0.826046 | 0.835179 | +0.009132 | 5/5 |
| D-MPNN | achiral_macro_auc | 0.845098 | 0.840252 | -0.004846 | 1/5 |
| MolKGNN | pair_accuracy | 0.504000 | 0.514500 | +0.010500 | 4/5 |
| MolKGNN | macro_auc | 0.837828 | 0.838705 | +0.000877 | 3/5 |
| MolKGNN | macro_ap | 0.428670 | 0.426940 | -0.001731 | 1/5 |
| MolKGNN | jaccard | 0.328932 | 0.337522 | +0.008590 | 4/5 |
| MolKGNN | specified_jaccard | 0.344844 | 0.351099 | +0.006256 | 2/5 |
| MolKGNN | achiral_jaccard | 0.305100 | 0.317186 | +0.012087 | 5/5 |
| MolKGNN | specified_macro_auc | 0.827833 | 0.829407 | +0.001574 | 3/5 |
| MolKGNN | achiral_macro_auc | 0.820399 | 0.822241 | +0.001842 | 5/5 |

## Odor: manuscript pooled summary

| Metric | Paired Δ | t | Positive comparisons |
|---|---:|---:|---:|
| pair_accuracy | +0.019333 | 3.26 | 12/15 |
| macro_auc | +0.000670 | 0.58 | 9/15 |
| macro_ap | -0.000941 | -0.45 | 8/15 |
| jaccard | +0.013244 | 3.96 | 13/15 |
| specified_jaccard | +0.010475 | 2.27 | 8/15 |
| achiral_jaccard | +0.017391 | 6.21 | 15/15 |
| specified_macro_auc | +0.004001 | 1.59 | 10/15 |
| achiral_macro_auc | -0.001166 | -0.76 | 9/15 |

The pooled summary follows the manuscript's three-backbone × five-seed convention. These comparisons share a dataset; they are not 15 independent dataset experiments.

`aggregate.csv` contains every numeric evaluation field. `diagnostics.csv` includes stereo-versus-blind and E/Z-versus-ChiENN paired comparisons. `sources.json` records the SHA-256 of each input result.
