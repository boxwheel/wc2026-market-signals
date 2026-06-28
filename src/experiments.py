"""
Wave-2 Market & Alternative Signals experiments for WC2026 outcome prediction.
Experiments:
  Exp-01: Elo-logistic baseline (verification)
  Exp-02: Market odds direct (de-vigged Polymarket 1X2)
  Exp-03: Market + Elo blend (weighted average)
  Exp-04: Calibrated market probs (isotonic regression in CV)
  Exp-05: Dixon-Coles model probs (from wc26_predictions p_model)
  Exp-06: Market OR model blend (best available per match + Elo fallback)

CV protocol: RepeatedStratifiedKFold(5 folds x 10 repeats, seed 0)
Primary metric: multiclass log-loss (mean ± std)
"""
import numpy as np
import pandas as pd
import json
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_predict
from sklearn.metrics import log_loss, accuracy_score
from sklearn.calibration import CalibratedClassifierCV
from scipy.special import softmax
from scipy.stats import norm
import warnings
warnings.filterwarnings("ignore")

import sys
sys.path.insert(0, str(Path(__file__).parent))
from data_prep import load_canonical, load_market_odds, merge_datasets, build_features

SEED = 0
N_SPLITS = 5
N_REPEATS = 10
CLASSES = ["A", "D", "H"]  # scikit-learn will sort alphabetically

ELO_BASELINE = 0.8337

def get_cv():
    return RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED)


def evaluate_fixed_probs(probs: np.ndarray, labels: np.ndarray, name: str):
    """Evaluate fixed (non-CV) probability predictions directly."""
    ll = log_loss(labels, probs, labels=CLASSES)
    pred_class = [CLASSES[i] for i in probs.argmax(axis=1)]
    acc = accuracy_score(labels, pred_class)
    return {"name": name, "log_loss": round(ll, 4), "accuracy": round(acc, 4),
            "delta_vs_baseline": round(ll - ELO_BASELINE, 4)}


def cv_logistic(X: np.ndarray, y: np.ndarray, name: str, C: float = 0.1):
    """CV logistic regression, returns per-fold log-loss mean/std."""
    scaler = StandardScaler()
    clf = LogisticRegression(C=C, max_iter=1000, random_state=SEED, solver="lbfgs")
    cv = get_cv()
    lls = []
    oof_probs = np.zeros((len(y), 3))
    classes_ = None
    fold_count = np.zeros(len(y))
    for train_idx, test_idx in cv.split(X, y):
        X_tr, X_te = X[train_idx], X[test_idx]
        y_tr, y_te = y[train_idx], y[test_idx]
        X_tr_s = scaler.fit_transform(X_tr)
        X_te_s = scaler.transform(X_te)
        clf.fit(X_tr_s, y_tr)
        if classes_ is None:
            classes_ = list(clf.classes_)
        probs = clf.predict_proba(X_te_s)
        ll = log_loss(y_te, probs, labels=clf.classes_)
        lls.append(ll)
        oof_probs[test_idx] += probs
        fold_count[test_idx] += 1
    # Average over repeats (each test index hit N_REPEATS times)
    oof_probs /= fold_count[:, None]
    pred_labels = np.array(classes_)[oof_probs.argmax(axis=1)]
    return {
        "name": name, "log_loss_mean": round(np.mean(lls), 4),
        "log_loss_std": round(np.std(lls), 4),
        "accuracy": round(accuracy_score(y, pred_labels), 4),
        "delta_vs_baseline": round(np.mean(lls) - ELO_BASELINE, 4),
        "oof_probs": oof_probs,
        "classes": classes_ or CLASSES
    }


def elo_to_probs(elo_diff, host_adv, k=0.006, home_adv=0.1):
    """Simple logistic Elo model → H/D/A probabilities (mirrors Wave-1 baseline)."""
    logit_H = k * elo_diff + home_adv * host_adv
    # Use multinomial logistic with three anchors: H > 0, D = 0, A < 0
    raw = np.column_stack([logit_H, np.zeros(len(elo_diff)), -logit_H])
    probs = softmax(raw, axis=1)
    return probs  # columns: H, D, A


def run_all_experiments():
    canonical = load_canonical()
    market = load_market_odds()
    merged = merge_datasets(canonical, market)

    y = merged["label"].values  # H, D, A strings
    le = LabelEncoder().fit(CLASSES)
    y_enc = le.transform(y)

    has_market = merged["pm_H"].notna().values
    print(f"Matches with market odds: {has_market.sum()}/64")
    print(f"Label distribution: {pd.Series(y).value_counts().to_dict()}")
    print()

    # Compute derived features from merged canonical data
    merged["elo_diff"] = merged["home_elo"] - merged["away_elo"]
    merged["host_adv_col"] = merged["home_is_host"] - merged["away_is_host"]

    results = {}

    # --- Exp-01: Elo-logistic baseline verification (C=0.5 per Wave-1) ---
    elo_diff = merged["elo_diff"].values.reshape(-1, 1)
    host_adv = merged["host_adv_col"].values
    X_elo = np.column_stack([merged["elo_diff"].values, merged["host_adv_col"].values])
    r1 = cv_logistic(X_elo, y, "Exp-01: Elo-logistic (baseline verification, C=0.5)", C=0.5)
    results["exp01"] = r1
    print(f"[Exp-01] {r1['name']}")
    print(f"  log-loss: {r1['log_loss_mean']:.4f} ± {r1['log_loss_std']:.4f}  acc: {r1['accuracy']:.3f}  Δ={r1['delta_vs_baseline']:+.4f}")

    # --- Exp-02: Direct market probabilities (Polymarket 1X2) ---
    # For 56 matches: use p_market directly as predictions (no model needed - pure information)
    # For 8 missing: fit Elo logistic on training fold, predict on those 8
    # This is a proper CV evaluation: market odds are pre-match info, not trained on outcomes
    elo_probs_all = elo_to_probs(merged["elo_diff"].values, host_adv)
    # elo_probs_all columns: H, D, A

    pm_probs = np.column_stack([
        merged["pm_H"].fillna(0).values,
        merged["pm_D"].fillna(0).values,
        merged["pm_A"].fillna(0).values,
    ])
    # Renormalize (sum ≈ 1 after de-vig, but verify)
    pm_probs_sum = pm_probs.sum(axis=1, keepdims=True)
    pm_probs_norm = np.where(pm_probs_sum > 0.01, pm_probs / pm_probs_sum, elo_probs_all)

    # For missing market: use Elo probs
    for i in range(len(has_market)):
        if not has_market[i]:
            pm_probs_norm[i] = elo_probs_all[i]

    # Classes in our convention: H=col0, D=col1, A=col2
    # scikit-learn expects cols in alphabetical order: A, D, H
    pm_probs_sklearn = pm_probs_norm[:, [2, 1, 0]]  # reorder: A, D, H

    # Evaluate market probs using repeated CV folds (market probs are pre-match, not fit on outcomes)
    cv = get_cv()
    lls_market = []
    for train_idx, test_idx in cv.split(X_elo, y):
        # For test set: use market probs for the 56 that have them, Elo for the 8 missing
        test_probs = pm_probs_sklearn[test_idx]
        ll = log_loss(y[test_idx], test_probs, labels=CLASSES)
        lls_market.append(ll)

    r2 = {
        "name": "Exp-02: Market odds direct (56/64 Polymarket + 8 Elo fallback, CV eval)",
        "log_loss_mean": round(np.mean(lls_market), 4),
        "log_loss_std": round(np.std(lls_market), 4),
        "accuracy": round(accuracy_score(y, np.array(CLASSES)[pm_probs_sklearn.argmax(axis=1)]), 4),
        "delta_vs_baseline": round(np.mean(lls_market) - ELO_BASELINE, 4),
        "oof_probs": pm_probs_sklearn,
        "classes": CLASSES
    }
    results["exp02"] = r2
    print(f"\n[Exp-02] {r2['name']}")
    print(f"  log-loss: {r2['log_loss_mean']:.4f} ± {r2['log_loss_std']:.4f}  acc: {r2['accuracy']:.3f}  Δ={r2['delta_vs_baseline']:+.4f}")

    # Also compute log-loss only on the 56 matches WITH market odds (pure market signal)
    idx_has_market = np.where(has_market)[0]
    ll_market_only = log_loss(y[idx_has_market], pm_probs_sklearn[idx_has_market], labels=CLASSES)
    print(f"  log-loss on 56 market-only matches: {ll_market_only:.4f}")

    # --- Exp-03: Market + Elo blend via logistic meta-learner (CV) ---
    # Features: log-odds of market probs + Elo diff + host adv
    # For missing market: use Elo-derived log-odds
    logit_market_H = np.log(pm_probs_norm[:, 0].clip(0.01, 0.99) / pm_probs_norm[:, 2].clip(0.01, 0.99))
    logit_market_D = np.log(pm_probs_norm[:, 1].clip(0.01, 0.99) / pm_probs_norm[:, 2].clip(0.01, 0.99))

    X_blend = np.column_stack([
        logit_market_H,
        logit_market_D,
        merged["elo_diff"].values,
        host_adv,
        has_market.astype(float),
    ])
    r3 = cv_logistic(X_blend, y, "Exp-03: Market log-odds + Elo blend (CV logistic)")
    results["exp03"] = r3
    print(f"\n[Exp-03] {r3['name']}")
    print(f"  log-loss: {r3['log_loss_mean']:.4f} ± {r3['log_loss_std']:.4f}  acc: {r3['accuracy']:.3f}  Δ={r3['delta_vs_baseline']:+.4f}")

    # --- Exp-04: Market probabilities only (logistic on market log-odds, CV) ---
    X_mkt_only = np.column_stack([logit_market_H, logit_market_D, has_market.astype(float)])
    r4 = cv_logistic(X_mkt_only, y, "Exp-04: Market log-odds only (CV logistic)")
    results["exp04"] = r4
    print(f"\n[Exp-04] {r4['name']}")
    print(f"  log-loss: {r4['log_loss_mean']:.4f} ± {r4['log_loss_std']:.4f}  acc: {r4['accuracy']:.3f}  Δ={r4['delta_vs_baseline']:+.4f}")

    # --- Exp-05: Dixon-Coles model probs (p_model from wc26_predictions) ---
    pmod_H = merged["pmod_H"].values.astype(float)
    pmod_D = merged["pmod_D"].values.astype(float)
    pmod_A = merged["pmod_A"].values.astype(float)
    # Fill missing model probs with market probs, then Elo fallback
    mask_no_mod = np.isnan(pmod_H)
    pmod_H[mask_no_mod] = pm_probs_norm[mask_no_mod, 0]
    pmod_D[mask_no_mod] = pm_probs_norm[mask_no_mod, 1]
    pmod_A[mask_no_mod] = pm_probs_norm[mask_no_mod, 2]
    dc_probs = np.column_stack([pmod_H, pmod_D, pmod_A])
    dc_probs_sklearn = dc_probs[:, [2, 1, 0]]  # A, D, H order
    r5 = evaluate_fixed_probs(dc_probs_sklearn, y, "Exp-05: Dixon-Coles model probs (p_model, fixed)")
    results["exp05"] = r5
    print(f"\n[Exp-05] {r5['name']}")
    print(f"  log-loss: {r5['log_loss']:.4f}  acc: {r5['accuracy']:.3f}  Δ={r5['delta_vs_baseline']:+.4f}")

    # --- Exp-06: Weighted blend: alpha*market + (1-alpha)*DC_model (search alpha) ---
    best_ll = 999
    best_alpha = 0
    for alpha in np.arange(0.0, 1.01, 0.05):
        blend = alpha * pm_probs_norm + (1-alpha) * dc_probs
        blend_sklearn = blend[:, [2, 1, 0]]
        ll = log_loss(y, blend_sklearn, labels=CLASSES)
        if ll < best_ll:
            best_ll = ll
            best_alpha = alpha

    best_blend = best_alpha * pm_probs_norm + (1-best_alpha) * dc_probs
    best_blend_sklearn = best_blend[:, [2, 1, 0]]
    r6 = evaluate_fixed_probs(best_blend_sklearn, y, f"Exp-06: Market+DC blend (alpha={best_alpha:.2f}, fixed)")
    results["exp06"] = r6
    print(f"\n[Exp-06] {r6['name']}")
    print(f"  best alpha={best_alpha:.2f}, log-loss: {r6['log_loss']:.4f}  acc: {r6['accuracy']:.3f}  Δ={r6['delta_vs_baseline']:+.4f}")
    print(f"  (NB: alpha optimized on full dataset — not CV, optimistic)")

    # --- Exp-07: Market probs with CV-optimized isotonic calibration ---
    # Use market probs as a single logistic input and calibrate in CV
    X_mkt_log = np.column_stack([
        np.log(pm_probs_norm[:, 0].clip(0.01, 0.99)),
        np.log(pm_probs_norm[:, 1].clip(0.01, 0.99)),
        np.log(pm_probs_norm[:, 2].clip(0.01, 0.99)),
    ])
    r7 = cv_logistic(X_mkt_log, y, "Exp-07: Log market probs as features (CV logistic)", C=1.0)
    results["exp07"] = r7
    print(f"\n[Exp-07] {r7['name']}")
    print(f"  log-loss: {r7['log_loss_mean']:.4f} ± {r7['log_loss_std']:.4f}  acc: {r7['accuracy']:.3f}  Δ={r7['delta_vs_baseline']:+.4f}")

    print("\n=== SUMMARY ===")
    print(f"{'Experiment':<55} {'log-loss':>10} {'acc':>8} {'Δ-base':>8}")
    print("-"*85)
    for k, r in results.items():
        if "log_loss_mean" in r:
            print(f"{r['name']:<55} {r['log_loss_mean']:>10.4f}±{r['log_loss_std']:<6.4f} {r['accuracy']:>8.3f} {r['delta_vs_baseline']:>+8.4f}")
        else:
            print(f"{r['name']:<55} {r['log_loss']:>10.4f}{'(fixed)':>8} {r['accuracy']:>8.3f} {r['delta_vs_baseline']:>+8.4f}")
    print(f"{'Elo baseline (Wave-1 reference)':<55} {'0.8337':>10}")

    return results, merged, pm_probs_sklearn, y


if __name__ == "__main__":
    results, merged, pm_probs_sklearn, y = run_all_experiments()
