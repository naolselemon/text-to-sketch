# Stroke-Ordering Quantitative Evaluation

## Evaluation configuration

| Setting | Value |
|---|---|
| Images evaluated | 2 |
| Sketch directory | data\processed\sketches\test_ordering |
| Codebook | data\processed\sketch_token\codebook.npy |
| RDP epsilon | 1.0 |
| Vectorizer | centerline |
| Threshold profile | hysteresis |
| Junction tolerance | 2.0 px |
| Normalization extent | 1.0 |
| Sampling seed | 1 |

## Macro means

Bold values are best according to the declared metric direction. All methods used the same vectorized input.

| Metric | Better | Continuity-greedy | Continuity-topology | Directional bias | NN-greedy | TSP |
|---|---:|---:|---:|---:|---:|---:|
| Output strokes | Lower | **577.50** | 793.50 | 1,944.00 | 1,944.00 | 1,944.00 |
| Branch joins | Higher | **1,366.50** | 1,150.50 | 0.00 | 0.00 | 0.00 |
| Branch join rate | Higher | **69.57%** | 58.37% | 0.00% | 0.00% | 0.00% |
| Pen lifts | Lower | **576.50** | 792.50 | 1,943.00 | 1,943.00 | 1,943.00 |
| Joinable pen lifts | Lower | **0.00** | 122.50 | 218.00 | 1,457.50 | 1,457.50 |
| Mean continuous trajectory length (px) | Higher | **32.96** | 23.58 | 9.89 | 9.89 | 9.89 |
| Median continuous trajectory length (px) | Higher | **13.25** | 6.04 | 4.79 | 4.79 | 4.79 |
| Maximum continuous trajectory length (px) | Higher | **681.50** | 511.53 | 106.20 | 106.20 | 106.20 |
| Output points | Lower | 3,547.50 | **3,441.50** | 4,592.00 | 4,592.00 | 4,592.00 |
| Encoded tokens | Lower | **6,108.50** | 6,619.00 | 11,317.00 | 11,381.50 | 11,381.50 |
| Separator tokens | Lower | **1,149.00** | 1,580.00 | 3,867.50 | 3,858.00 | 3,858.00 |
| Modeled drawing duration (s) | Lower | **194.76** | 247.67 | 531.67 | 531.67 | 531.67 |
| Adjacency status | Higher | uncomputable | ok | no_joins | no_joins | no_joins |
| Adjacency join count | Higher | null | **1,150** | 0 | 0 | 0 |
| Adjacency precision | Higher | null | **1.00** | null | null | null |
| Adjacency recall | Higher | null | **0.33** | 0.00 | 0.00 | 0.00 |
| Adjacency F1 | Higher | null | **0.50** | null | null | null |

## Continuity-topology head-to-head

Wins and losses are counted per sketch from Continuity-topology's perspective.

| Metric | Baseline | Wins | Ties | Losses |
|---|---|---:|---:|---:|
| Output strokes | Continuity-greedy | 0 | 0 | 2 |
| Output strokes | Directional bias | 2 | 0 | 0 |
| Output strokes | NN-greedy | 2 | 0 | 0 |
| Output strokes | TSP | 2 | 0 | 0 |
| Branch joins | Continuity-greedy | 0 | 0 | 2 |
| Branch joins | Directional bias | 2 | 0 | 0 |
| Branch joins | NN-greedy | 2 | 0 | 0 |
| Branch joins | TSP | 2 | 0 | 0 |
| Branch join rate | Continuity-greedy | 0 | 0 | 2 |
| Branch join rate | Directional bias | 2 | 0 | 0 |
| Branch join rate | NN-greedy | 2 | 0 | 0 |
| Branch join rate | TSP | 2 | 0 | 0 |
| Pen lifts | Continuity-greedy | 0 | 0 | 2 |
| Pen lifts | Directional bias | 2 | 0 | 0 |
| Pen lifts | NN-greedy | 2 | 0 | 0 |
| Pen lifts | TSP | 2 | 0 | 0 |
| Joinable pen lifts | Continuity-greedy | 0 | 0 | 2 |
| Joinable pen lifts | Directional bias | 2 | 0 | 0 |
| Joinable pen lifts | NN-greedy | 2 | 0 | 0 |
| Joinable pen lifts | TSP | 2 | 0 | 0 |
| Mean continuous trajectory length (px) | Continuity-greedy | 0 | 0 | 2 |
| Mean continuous trajectory length (px) | Directional bias | 2 | 0 | 0 |
| Mean continuous trajectory length (px) | NN-greedy | 2 | 0 | 0 |
| Mean continuous trajectory length (px) | TSP | 2 | 0 | 0 |
| Median continuous trajectory length (px) | Continuity-greedy | 0 | 0 | 2 |
| Median continuous trajectory length (px) | Directional bias | 2 | 0 | 0 |
| Median continuous trajectory length (px) | NN-greedy | 2 | 0 | 0 |
| Median continuous trajectory length (px) | TSP | 2 | 0 | 0 |
| Maximum continuous trajectory length (px) | Continuity-greedy | 0 | 0 | 2 |
| Maximum continuous trajectory length (px) | Directional bias | 2 | 0 | 0 |
| Maximum continuous trajectory length (px) | NN-greedy | 2 | 0 | 0 |
| Maximum continuous trajectory length (px) | TSP | 2 | 0 | 0 |
| Output points | Continuity-greedy | 2 | 0 | 0 |
| Output points | Directional bias | 2 | 0 | 0 |
| Output points | NN-greedy | 2 | 0 | 0 |
| Output points | TSP | 2 | 0 | 0 |
| Encoded tokens | Continuity-greedy | 0 | 0 | 2 |
| Encoded tokens | Directional bias | 2 | 0 | 0 |
| Encoded tokens | NN-greedy | 2 | 0 | 0 |
| Encoded tokens | TSP | 2 | 0 | 0 |
| Separator tokens | Continuity-greedy | 0 | 0 | 2 |
| Separator tokens | Directional bias | 2 | 0 | 0 |
| Separator tokens | NN-greedy | 2 | 0 | 0 |
| Separator tokens | TSP | 2 | 0 | 0 |
| Modeled drawing duration (s) | Continuity-greedy | 0 | 0 | 2 |
| Modeled drawing duration (s) | Directional bias | 2 | 0 | 0 |
| Modeled drawing duration (s) | NN-greedy | 2 | 0 | 0 |
| Modeled drawing duration (s) | TSP | 2 | 0 | 0 |
| Adjacency status | Continuity-greedy | 0 | 0 | 2 |
| Adjacency status | Directional bias | 0 | 0 | 2 |
| Adjacency status | NN-greedy | 0 | 0 | 2 |
| Adjacency status | TSP | 0 | 0 | 2 |
| Adjacency join count | Continuity-greedy | 0 | 0 | 0 |
| Adjacency join count | Directional bias | 2 | 0 | 0 |
| Adjacency join count | NN-greedy | 2 | 0 | 0 |
| Adjacency join count | TSP | 2 | 0 | 0 |
| Adjacency precision | Continuity-greedy | 0 | 0 | 0 |
| Adjacency precision | Directional bias | 0 | 0 | 0 |
| Adjacency precision | NN-greedy | 0 | 0 | 0 |
| Adjacency precision | TSP | 0 | 0 | 0 |
| Adjacency recall | Continuity-greedy | 0 | 0 | 0 |
| Adjacency recall | Directional bias | 2 | 0 | 0 |
| Adjacency recall | NN-greedy | 2 | 0 | 0 |
| Adjacency recall | TSP | 2 | 0 | 0 |
| Adjacency F1 | Continuity-greedy | 0 | 0 | 0 |
| Adjacency F1 | Directional bias | 0 | 0 | 0 |
| Adjacency F1 | NN-greedy | 0 | 0 | 0 |
| Adjacency F1 | TSP | 0 | 0 | 0 |

## Evidence files

- Complete JSON report: `metrics\preprocessing\5_method_comparison\report.json`
- This Markdown summary: `metrics\preprocessing\5_method_comparison\summary.md`

