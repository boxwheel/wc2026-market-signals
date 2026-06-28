"""
Head-to-head significance analysis: Market vs Elo on the 56 market-covered matches.
Uses paired t-test on per-match log-loss differences.
"""
import numpy as np
import pandas as pd
import json
from pathlib import Path
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.metrics import log_loss
import warnings
warnings.filterwarnings("ignore")

import sys
sys.path.insert(0, str(Path(__file__).parent))
from data_prep import load_canonical, load_market_odds, merge_datasets

SEED = 0
N_SPLITS = 5
N_REPEATS = 10
CLASSES = ["A", "D", "H"]
ELO_BASELINE = 0.8337
ARTIFACTS_DIR = Path(__file__).parent.parent / "artifacts"


def elo_probs_softmax(elo_diff, host_adv, k=0.005, h=0.1):
    logit = k * elo_diff + h * host_adv
    raw = np.column_stack([logit, np.zeros_like(logit), -logit])
    ex = np.exp(raw - raw.max(axis=1, keepdims=True))
    return ex / ex.sum(axis=1, keepdims=True)


def main():
    canonical = load_canonical()
    market = load_market_odds()
    merged = merge_datasets(canonical, market)

    y = merged["label"].values
    has_market = merged["pm_H"].notna().values
    host_adv = (merged["home_is_host"] - merged["away_is_host"]).values
    elo_diff = (merged["home_elo"] - merged["away_elo"]).values

    # Market probs (normalized), with Elo fallback for 8 missing
    elo_fb = elo_probs_softmax(elo_diff, host_adv)
    pm_raw = np.column_stack([merged["pm_H"].fillna(0).values,
                               merged["pm_D"].fillna(0).values,
                               merged["pm_A"].fillna(0).values])
    pm_sum = pm_raw.sum(axis=1, keepdims=True)
    pm_norm = np.where(pm_sum > 0.01, pm_raw / pm_sum, elo_fb)
    for i in range(len(has_market)):
        if not has_market[i]:
            pm_norm[i] = elo_fb[i]

    # Sklearn order (A, D, H)
    pm_sklearn = pm_norm[:, [2, 1, 0]]

    # === Head-to-head on 56 market-covered matches ===
    idx56 = np.where(has_market)[0]
    y56 = y[idx56]

    # Elo on those 56 matches (fitted Elo logistic on 56 train/test)
    X_elo_all = np.column_stack([elo_diff, host_adv])
    X_elo56 = X_elo_all[idx56]

    # Per-match log-loss: market vs Elo predictions on same 56 matches
    # Market: fixed per-match probabilities (pre-match, no CV needed)
    market_per_match_ll = np.array([
        -np.log(pm_sklearn[i, CLASSES.index(y[i])].clip(1e-15))
        for i in idx56
    ])

    # Elo logistic fitted on the 56 matches via LOOCV (unbiased estimate)
    from sklearn.model_selection import LeaveOneOut
    elo_per_match_ll = np.zeros(len(idx56))
    loo = LeaveOneOut()
    scaler = StandardScaler()
    clf = LogisticRegression(C=0.5, max_iter=1000, random_state=SEED, solver="lbfgs")
    for train_rel, test_rel in loo.split(X_elo56):
        X_tr_s = scaler.fit_transform(X_elo56[train_rel])
        X_te_s = scaler.transform(X_elo56[test_rel])
        clf.fit(X_tr_s, y56[train_rel])
        probs = clf.predict_proba(X_te_s)
        pred_class_idx = {c: i for i, c in enumerate(clf.classes_)}
        actual = y56[test_rel[0]]
        ll = -np.log(probs[0, pred_class_idx[actual]].clip(1e-15))
        elo_per_match_ll[test_rel[0]] = ll

    print("=== Head-to-head on 56 market-covered matches ===")
    print(f"Market log-loss (direct):  {market_per_match_ll.mean():.4f}")
    print(f"Elo logistic (LOO-CV):     {elo_per_match_ll.mean():.4f}")
    print(f"Market advantage:          {elo_per_match_ll.mean() - market_per_match_ll.mean():.4f}")

    # Paired t-test
    diff = elo_per_match_ll - market_per_match_ll  # positive = market better
    t_stat, p_val = stats.ttest_1samp(diff, 0)
    print(f"\nPaired t-test (56 matches): t={t_stat:.3f}, p={p_val:.4f}")
    print(f"Mean per-match improvement: {diff.mean():.4f} ± {diff.std():.4f}")

    # === CV fold-level comparison: Exp-06 vs Exp-01 ===
    print("\n=== CV fold-level comparison (64 matches): Market log-odds vs Elo ===")
    logit_mH = np.log(pm_norm[:, 0].clip(0.01, 0.99) / pm_norm[:, 2].clip(0.01, 0.99))
    logit_mD = np.log(pm_norm[:, 1].clip(0.01, 0.99) / pm_norm[:, 2].clip(0.01, 0.99))

    cv = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED)

    elo_lls = []
    mkt_lls = []
    X_mkt = np.column_stack([logit_mH, logit_mD, has_market.astype(float)])
    X_elo = np.column_stack([elo_diff, host_adv])

    for train_idx, test_idx in cv.split(X_elo, y):
        sc = StandardScaler()
        # Elo
        clf_e = LogisticRegression(C=0.5, max_iter=1000, random_state=SEED, solver="lbfgs")
        clf_e.fit(sc.fit_transform(X_elo[train_idx]), y[train_idx])
        elo_lls.append(log_loss(y[test_idx], clf_e.predict_proba(sc.transform(X_elo[test_idx])),
                                labels=clf_e.classes_))
        # Market log-odds
        clf_m = LogisticRegression(C=0.5, max_iter=1000, random_state=SEED, solver="lbfgs")
        clf_m.fit(sc.fit_transform(X_mkt[train_idx]), y[train_idx])
        mkt_lls.append(log_loss(y[test_idx], clf_m.predict_proba(sc.transform(X_mkt[test_idx])),
                                labels=clf_m.classes_))

    elo_lls = np.array(elo_lls)
    mkt_lls = np.array(mkt_lls)
    fold_diff = elo_lls - mkt_lls  # positive = market better
    t2, p2 = stats.ttest_1samp(fold_diff, 0)
    print(f"Elo CV LL:     {elo_lls.mean():.4f} ± {elo_lls.std():.4f}")
    print(f"Market CV LL:  {mkt_lls.mean():.4f} ± {mkt_lls.std():.4f}")
    print(f"Fold-diff mean: {fold_diff.mean():.4f} ± {fold_diff.std():.4f}")
    print(f"Paired t-test ({len(fold_diff)} folds): t={t2:.3f}, p={p2:.4f}")
    sig = "SIGNIFICANT (p<0.05)" if p2 < 0.05 else ("MARGINAL (p<0.1)" if p2 < 0.1 else "NOT SIGNIFICANT")
    print(f"Significance: {sig}")

    # Save significance test results
    sig_out = {
        "head_to_head_56_matches": {
            "market_logloss": round(float(market_per_match_ll.mean()), 4),
            "elo_logloss_loocv": round(float(elo_per_match_ll.mean()), 4),
            "market_advantage": round(float(diff.mean()), 4),
            "t_stat": round(float(t_stat), 4),
            "p_value": round(float(p_val), 4),
        },
        "cv_comparison_64_matches": {
            "elo_ll_mean": round(float(elo_lls.mean()), 4),
            "elo_ll_std": round(float(elo_lls.std()), 4),
            "market_ll_mean": round(float(mkt_lls.mean()), 4),
            "market_ll_std": round(float(mkt_lls.std()), 4),
            "fold_diff_mean": round(float(fold_diff.mean()), 4),
            "fold_diff_std": round(float(fold_diff.std()), 4),
            "t_stat": round(float(t2), 4),
            "p_value": round(float(p2), 4),
            "significance": sig,
        }
    }

    with open(ARTIFACTS_DIR / "significance_tests.json", "w") as f:
        json.dump(sig_out, f, indent=2)
    print(f"\nSaved significance_tests.json")
    return sig_out


if __name__ == "__main__":
    main()
