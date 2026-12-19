# Published results on the same datasets

How our numbers sit next to published work. Protocols differ a lot between
papers, so each row states the split. Numbers marked "abstract" were read from
the paper's abstract or landing page; check the full text before quoting them
in the paper.

## Scania APS (official test set, cost = 10·FP + 500·FN)

| Source | Method | Test cost | Notes |
|---|---|---|---|
| IDA 2016 challenge, 1st: Costa & Nascimento (2016), *IDA 2016 Industrial Challenge: Using Machine Learning for Predicting Failures*, LNCS 9897 | Random forest, soft-impute | 9,920 (542 FP, 9 FN) | Official leaderboard on the [UCI page](https://archive.ics.uci.edu/dataset/421) |
| IDA 2016, 2nd: Gondek, Hafner & Sampson (2016), *Prediction of failures in the air pressure system of Scania trucks using a random forest and feature engineering*, LNCS 9897 | Random forest + features | 10,900 (490 FP, 12 FN) | UCI page |
| IDA 2016, 3rd: Garnaik, Das, Sreepada & Patra (2016) | – | 11,480 (398 FP, 15 FN) | UCI page |
| **This work** | XGBoost, class weights, threshold from training OOF only | **8,660** (466 FP, 8 FN) at seed 42; **8,050-10,610** over 5 other seeds (mean 9,890) | Test set opened once |

Reading: the threshold method puts a plain XGBoost level with the challenge winner; it does not clearly beat it. Later non-peer-reviewed projects report 7,900-9,800 on the same test set; they are not citable but show
the result is in the expected range, not an outlier.

## PHM 2010 milling (wear regression, RMSE in µm)

| Source | Split | RMSE | Notes |
|---|---|---|---|
| Zhao & Mao (2026), *Cross-Tool Wear Prediction in Milling Using Multi-Sensor Features and a Dual-Gated, Position-Enhanced Transformer*, Machines 14(12):1412 | Leave-one-tool-out, 5 seeds | 5.30 mean (abstract) | Ridge on force amplitudes reported at roughly 3.3x their RMSE (~17.5) |
| He, Liu, Pang & Zhang (2023), *Wear Prediction of Tool Based on Modal Decomposition and MCNN-BiLSTM*, Processes 11(10):2988 | Train on two tools, test on the third | 8.30 / 12.85 / 7.67 (abstract) | Sequence deep model |
| Li et al. (2024), *Tool Wear Prediction Based on Residual Connection and Temporal Networks*, Machines 12(5):306 | **Random split** within C1, C4, C6 | ~3 (C1), ~2.1 after smoothing | Random split, comparable to our random-split 2.6 µm, not to leave-one-tool-out |
| **This work** | Leave-one-cutter-out | **22.5** (16.5 / 19.5 / 29.3) | Random split on the same features: 2.6 |

Reading: our tree model is weaker than deep sequence models under the honest
split. Part of the gap is structural: when C6 is held out, the training tools
never exceed 211 µm, while C6 reaches 235 µm, and tree models cannot
extrapolate past the training range. Our contribution on this dataset is the
size of the split effect (8.7x) and the decision policy, not state-of-the-art
regression. Published random-split results (~2-3 µm) match our own random-split
number, which supports the leakage point.

## MetroPT-3 (4 air-leak failures)

| Source | Method | Result | Notes |
|---|---|---|---|
| Davari, Veloso, Ribeiro, Pereira & Gama (2021), *Predictive maintenance based on anomaly detection using deep learning for air production unit in the railway industry*, IEEE DSAA | LSTM autoencoder | F-measure above 98% (window level) | Window-level scores, not event-level; not directly comparable |
| Veloso, Ribeiro, Pereira & Gama (2022), *The MetroPT dataset for predictive maintenance*, Scientific Data 9:764 | Dataset paper | – | Cite for the data |
| **This work** | Isolation Forest, threshold set on the other failures | **4/4 detected**, median 40 min after onset, 20 false alarms in 30 weeks | Event-level, leave-one-failure-out |

Several public (non-peer-reviewed) benchmarks report 4/4 detection at 0.3-1
false alarms a week with similar event-level scoring, in line with our result.
The lack of a shared event-level protocol in the peer-reviewed literature is
itself a point the paper can make.
