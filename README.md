# WC2026 Market & Alternative Signals (Wave-2)

Wave-2 workstream for the FIFA World Cup 2026 match-outcome prediction campaign.

## Goal
Beat the Elo-logistic baseline (CV log-loss 0.8337) using market odds and alternative rating systems.

## Data Sources
- **Canonical dataset**: [boxwheel/wc2026-trees-study](https://github.com/boxwheel/wc2026-trees-study)
- **Market odds (Polymarket 1X2)**: [amirdaraee/world-cup-predictions](https://github.com/amirdaraee/world-cup-predictions) — pre-match `p_market` probabilities for 56/64 group-stage matches
- **Historical international results**: 49,405 matches (1872–2026-06-10) from world-cup-predictions repo

## Methods
1. **World Football Elo (WFE)**: Recency-weighted Elo from historical results
2. **Glicko-2**: Probabilistic rating with uncertainty (RD)
3. **Market log-odds logistic**: De-vigged Polymarket 1X2 probabilities used as log-odds features in CV logistic regression

## Results (5-fold × 10-repeat CV, seed 0, 64 completed group-stage matches)

| Experiment | CV Log-Loss | ±Std | Accuracy | Δ vs Baseline |
|---|---|---|---|---|
| Elo-logistic (baseline replication) | 0.8374 | 0.1141 | 0.625 | +0.0037 |
| Market odds direct (56/64 + Elo fallback) | 0.8672 | 0.1216 | 0.625 | +0.0335 |
| Market + Elo blend | 0.8370 | 0.1008 | 0.578 | +0.0033 |
| Market + Elo + WFE + Glicko-2 | 0.8317 | 0.1182 | 0.578 | -0.0020 |
| **Market log-odds only (best)** | **0.8264** | **0.1487** | **0.594** | **-0.0073** |
| WFE + Glicko-2 only | 0.8580 | 0.1291 | 0.688 | +0.0243 |

**Reference Elo baseline (Wave-1):** 0.8337

**Verdict: FLAT** — 56/64 market matches give LL=0.8162 (Δ=-0.0175 vs baseline), but significance test p=0.42 (not significant with n=64).

## Reproduce
```bash
# Install dependencies
pip install pandas numpy scikit-learn scipy

# Clone and run
git clone <this-repo>
cd wc2026-market-signals

# Requires wc26_predictions data at /tmp/world-cup-predictions/
# and canonical fifa_data at ~/research/fifa_data/

python3 src/run_all.py
python3 src/significance.py
```

## Flywheel Campaign Node
Root: `646664d3-7ba6-5f80-952a-02d95baa722d` (black-butterfly-5248)
