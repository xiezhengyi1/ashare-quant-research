# Third-round point-in-time cash distribution signals

Design fixed before computing scores or returns. Training inputs are the physically clipped CSI 800 provider (2023 warm-up plus 2024–2025) and the archived Eastmoney full-market implementation table in round2/data/dividends_2024_2025.csv. No dated-vintage financial statement panel with broad 2024–2025 coverage was available locally. The reviewed archive paths include sampled filing collections and limited news subsets, so all four rules use implemented cash distributions. The 2026 same-schema Eastmoney file exists in data_audit (header only verified), and the Dolt test-provider source documents the same OHLC, volume, amount and factor contract. For this design, the four formulas share a potentially material dividend factor.

Eligibility each signal close: contemporaneous CSI 800 membership, positive close, adjustment factor and traded volume, at least 120 days of positive close and volume since provider start, trailing 20-market-session median amount at least 50,000 thousand CNY, and at least one qualifying cash event during the preceding 180 calendar days. Actual order sizing, cash constraints and execution checks are handled centrally. All candidate gross exposures equal 1.0.

A qualifying event has positive gross per-ten-share amount and implemented distribution status, with nonmissing registration and implementation notice dates at or before ex-date. It enters strictly after ex-date, enforcing that the recorded final terms appear only after the actual event. Event yield is gross per-share amount (amount / 10) divided by the positive raw close on the latest traded day strictly before ex-date (raw close = adjusted close / factor). Maximum age for that raw-close anchor is 15 calendar days. Retain event yields as dimensionless observations to avoid mixing cash amounts from different earlier share bases in a dividend history. Sum historical event yields in dates [t-180 days, t) to get Y180. N180 counts the qualifying events in the same window. W30 sums event yield × (31 - calendar days since ex-date) / 30 for ages 1–30. V60 is the 60-market-session standard deviation of stock adjusted close-to-close returns, with all 60 returns required. Within date, R is the average-tie cross-sectional percentile rank of the specified variable among eligible names for the relevant model. Rank high score first.

| Candidate | Score |
| --- | --- |
| pit_cash_yield | R(Y180) |
| pit_cash_repeat | 0.75 R(N180) + 0.25 R(Y180) |
| pit_cash_low_vol | 0.40 R(Y180) + 0.60 R(-V60) |
| pit_cash_recent | R(W30), with strictly positive W30 required |

Daily scoring windows A = 2024-07-01 to 2024-12-31, B = 2025-01-01 to 2025-06-30, C = 2025-07-01 to 2025-12-31. No return labels, data-fitted parameters, or forward earnings are used by these deterministic formulas, so there are no training labels to purge across folds. Signal dates remain confined to each fold and the common execution ledger controls which trades can occur in that fold.

Source audit before scoring: 4,732 valid cash events across 3,955 stocks in 2024 and 4,851 across 3,760 stocks in 2025, before CSI 800 membership and price-anchor filters. No duplicate (security, ex-date, report date) exists after source admission. The membership file spans 1,080 distinct names across the entire isolated provider. Cash history starts in January 2024 and the first scoring date has full 180-day event coverage. Score coverage is recorded separately after running the scorer.

## Signal dates and inference

The first signal closes for folds A, B and C are 2024-07-01, 2025-01-02 and 2025-07-01. Their first possible fills are the next session opens, 2024-07-02, 2025-01-03 and 2025-07-02. The common ledger determines actual fills. Eligibility is evaluated at each signal close. A held stock with a missing score has lost strategy eligibility and the ledger will attempt the exit at the next opening subject to execution constraints.

Training command from the project root:

    python experiments/stock_50pct_20261201/round3/fundamental/score.py train

After the central freeze authorizes this direction and specifies a single winner, run this command with that model and the authorized dates:

    python experiments/stock_50pct_20261201/round3/fundamental/score.py infer --model <frozen-model> --provider experiments/stock_50pct_20261201/data_audit/test_csi800_2025_20261130_dolt --events experiments/stock_50pct_20261201/round2/data/dividends_2024_2025.csv experiments/stock_50pct_20261201/data_audit/eastmoney_ex_dividends_20261130.csv --begin <first-authorized-date> --end <last-authorized-date>

The test provider must include 2025 warm-up market dates and prices. Both event archives are required to retain 2025 H2 implementations in the first 180-day 2026 windows. The first test selection uses the first authorized market session close, then the common ledger can fill on the next authorized session open. The scorer writes the specified candidate and fold TEST to inference_scores.pkl. If no stock qualifies at a signal close, one empty score retains the date in the file. The test_exposure.csv file has one row per authorized trading day.
