"""
Wave-2 Market & Alternative Signals — full experiment runner.
Produces final metrics, OOF probabilities, and saves all artifacts.
"""
import numpy as np
import pandas as pd
import json
import time
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.metrics import log_loss, accuracy_score
import warnings
warnings.filterwarnings("ignore")

import sys
sys.path.insert(0, str(Path(__file__).parent))
from data_prep import load_canonical, load_market_odds, merge_datasets
from alt_ratings import load_historical, compute_wfe_ratings, compute_glicko2_ratings, get_wc_ratings

SEED = 0
N_SPLITS = 5
N_REPEATS = 10
CLASSES = ["A", "D", "H"]
ELO_BASELINE = 0.8337
ARTIFACTS_DIR = Path(__file__).parent.parent / "artifacts"
ARTIFACTS_DIR.mkdir(exist_ok=True)


def get_cv():
    return RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED)


def run_cv(X, y, name, C=0.1):
    """CV logistic regression with full OOF tracking."""
    scaler = StandardScaler()
    clf = LogisticRegression(C=C, max_iter=1000, random_state=SEED, solver="lbfgs")
    cv = get_cv()
    lls = []
    oof_probs = np.zeros((len(y), 3))
    fold_count = np.zeros(len(y))
    classes_ = None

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

    oof_probs /= fold_count[:, None]
    pred_labels = np.array(classes_)[oof_probs.argmax(axis=1)]
    acc = accuracy_score(y, pred_labels)
    return {
        "name": name, "log_loss_mean": round(np.mean(lls), 4),
        "log_loss_std": round(np.std(lls), 4),
        "accuracy": round(acc, 4),
        "delta_vs_baseline": round(np.mean(lls) - ELO_BASELINE, 4),
        "oof_probs": oof_probs,
        "classes": classes_ or CLASSES,
    }


def eval_fixed(probs_sklearn, y, name, lls_cv=None):
    """Evaluate fixed predictions (no training); optionally pass CV fold losses."""
    ll = log_loss(y, probs_sklearn, labels=CLASSES)
    pred_labels = np.array(CLASSES)[probs_sklearn.argmax(axis=1)]
    acc = accuracy_score(y, pred_labels)
    return {
        "name": name,
        "log_loss": round(ll, 4),
        "log_loss_cv_mean": round(np.mean(lls_cv), 4) if lls_cv else None,
        "log_loss_cv_std": round(np.std(lls_cv), 4) if lls_cv else None,
        "accuracy": round(acc, 4),
        "delta_vs_baseline": round(ll - ELO_BASELINE, 4),
        "oof_probs": probs_sklearn,
        "classes": CLASSES,
    }


def main():
    t0 = time.time()
    print("=== Wave-2: Market & Alternative Signals for WC2026 ===\n")

    # ── Load data ──────────────────────────────────────────────────────────────
    print("Loading data...")
    canonical = load_canonical()
    market = load_market_odds()
    merged = merge_datasets(canonical, market)
    print(f"  {len(merged)} completed matches, {merged['pm_H'].notna().sum()} with market odds\n")

    y = merged["label"].values
    has_market = merged["pm_H"].notna().values
    host_adv = (merged["home_is_host"] - merged["away_is_host"]).values
    elo_diff = (merged["home_elo"] - merged["away_elo"]).values

    # ── Alternative ratings ────────────────────────────────────────────────────
    print("Computing alternative ratings (WFE + Glicko-2)...")
    hist = load_historical()
    wfe_ratings = compute_wfe_ratings(hist)
    g2 = compute_glicko2_ratings(hist, period_months=3)
    alt_df = get_wc_ratings(wfe_ratings, g2)
    print(f"  WFE + Glicko-2 for {len(alt_df)} teams\n")

    # Map alternative ratings to matches
    def get_alt(team, col):
        return alt_df.loc[team, col] if team in alt_df.index else np.nan

    merged["home_wfe"] = merged["home_team_name"].apply(lambda t: get_alt(t, "wfe_rating"))
    merged["away_wfe"] = merged["away_team_name"].apply(lambda t: get_alt(t, "wfe_rating"))
    merged["home_g2r"] = merged["home_team_name"].apply(lambda t: get_alt(t, "glicko2_rating"))
    merged["away_g2r"] = merged["away_team_name"].apply(lambda t: get_alt(t, "glicko2_rating"))
    merged["home_g2rd"] = merged["home_team_name"].apply(lambda t: get_alt(t, "glicko2_rd"))
    merged["away_g2rd"] = merged["away_team_name"].apply(lambda t: get_alt(t, "glicko2_rd"))

    wfe_diff = (merged["home_wfe"] - merged["away_wfe"]).fillna(0).values
    g2_diff = (merged["home_g2r"] - merged["away_g2r"]).fillna(0).values
    g2_rd_sum = (merged["home_g2rd"] + merged["away_g2rd"]).fillna(350).values

    # ── Market probabilities ───────────────────────────────────────────────────
    # Build Elo-based fallback for missing market matches
    def elo_probs_softmax(diff, host):
        logit = 0.005 * diff + 0.1 * host
        raw = np.column_stack([logit, np.zeros_like(logit), -logit])
        ex = np.exp(raw - raw.max(axis=1, keepdims=True))
        return ex / ex.sum(axis=1, keepdims=True)  # H, D, A

    elo_fb = elo_probs_softmax(elo_diff, host_adv)

    pm_raw = np.column_stack([merged["pm_H"].fillna(0).values,
                               merged["pm_D"].fillna(0).values,
                               merged["pm_A"].fillna(0).values])
    pm_sum = pm_raw.sum(axis=1, keepdims=True)
    pm_norm = np.where(pm_sum > 0.01, pm_raw / pm_sum, elo_fb)
    for i in range(len(has_market)):
        if not has_market[i]:
            pm_norm[i] = elo_fb[i]

    # sklearn order: A, D, H
    pm_sklearn = pm_norm[:, [2, 1, 0]]

    # ── Run experiments ────────────────────────────────────────────────────────
    results = {}

    # Exp-01: Elo-logistic baseline verification (C=0.5 per Wave-1)
    X_elo = np.column_stack([elo_diff, host_adv])
    r1 = run_cv(X_elo, y, "Exp-01: Elo-logistic baseline (C=0.5, Wave-1 replication)", C=0.5)
    results["exp01"] = r1
    print(f"[01] {r1['name']}")
    print(f"     LL={r1['log_loss_mean']:.4f}±{r1['log_loss_std']:.4f}  acc={r1['accuracy']:.3f}  Δ={r1['delta_vs_baseline']:+.4f}")

    # Exp-02: Market probabilities direct (CV evaluation — probs are pre-match, not trained)
    cv = get_cv()
    lls_mkt = [log_loss(y[ti], pm_sklearn[ti], labels=CLASSES)
               for _, ti in cv.split(X_elo, y)]
    r2 = eval_fixed(pm_sklearn, y, "Exp-02: Market odds direct (56/64 Polymarket + Elo fallback)", lls_mkt)
    results["exp02"] = r2
    print(f"\n[02] {r2['name']}")
    print(f"     LL(full-data)={r2['log_loss']:.4f}  LL(CV)={r2['log_loss_cv_mean']:.4f}±{r2['log_loss_cv_std']:.4f}  acc={r2['accuracy']:.3f}  Δ={r2['delta_vs_baseline']:+.4f}")

    # Exp-02b: Market only on the 56 matches that have real odds
    idx56 = np.where(has_market)[0]
    ll56 = log_loss(y[idx56], pm_sklearn[idx56], labels=CLASSES)
    print(f"     LL on 56 market-covered matches: {ll56:.4f}")

    # Exp-03: Market log-odds + Elo blend (CV logistic)
    logit_mH = np.log(pm_norm[:, 0].clip(0.01, 0.99) / pm_norm[:, 2].clip(0.01, 0.99))
    logit_mD = np.log(pm_norm[:, 1].clip(0.01, 0.99) / pm_norm[:, 2].clip(0.01, 0.99))
    X_blend = np.column_stack([logit_mH, logit_mD, elo_diff, host_adv, has_market.astype(float)])
    r3 = run_cv(X_blend, y, "Exp-03: Market log-odds + Elo + host blend (CV logistic, C=0.1)", C=0.1)
    results["exp03"] = r3
    print(f"\n[03] {r3['name']}")
    print(f"     LL={r3['log_loss_mean']:.4f}±{r3['log_loss_std']:.4f}  acc={r3['accuracy']:.3f}  Δ={r3['delta_vs_baseline']:+.4f}")

    # Exp-04: Market + Elo + WFE + Glicko-2 blend (CV logistic)
    X_all = np.column_stack([logit_mH, logit_mD, elo_diff, host_adv,
                              wfe_diff, g2_diff, g2_rd_sum, has_market.astype(float)])
    r4 = run_cv(X_all, y, "Exp-04: Market + Elo + WFE + Glicko-2 blend (CV logistic, C=0.1)", C=0.1)
    results["exp04"] = r4
    print(f"\n[04] {r4['name']}")
    print(f"     LL={r4['log_loss_mean']:.4f}±{r4['log_loss_std']:.4f}  acc={r4['accuracy']:.3f}  Δ={r4['delta_vs_baseline']:+.4f}")

    # Exp-05: WFE + Glicko-2 only (no market, no campaign Elo) — alt ratings baseline
    X_alt = np.column_stack([wfe_diff, g2_diff, g2_rd_sum, host_adv])
    r5 = run_cv(X_alt, y, "Exp-05: WFE + Glicko-2 only (alt ratings baseline, C=0.5)", C=0.5)
    results["exp05"] = r5
    print(f"\n[05] {r5['name']}")
    print(f"     LL={r5['log_loss_mean']:.4f}±{r5['log_loss_std']:.4f}  acc={r5['accuracy']:.3f}  Δ={r5['delta_vs_baseline']:+.4f}")

    # Exp-06: Market log-odds only (CV logistic)
    X_mkt = np.column_stack([logit_mH, logit_mD, has_market.astype(float)])
    r6 = run_cv(X_mkt, y, "Exp-06: Market log-odds only (CV logistic, C=0.5)", C=0.5)
    results["exp06"] = r6
    print(f"\n[06] {r6['name']}")
    print(f"     LL={r6['log_loss_mean']:.4f}±{r6['log_loss_std']:.4f}  acc={r6['accuracy']:.3f}  Δ={r6['delta_vs_baseline']:+.4f}")

    # Exp-07: Best CV model — market + WFE + Glicko-2 (no campaign Elo)
    X_best = np.column_stack([logit_mH, logit_mD, wfe_diff, g2_diff, g2_rd_sum,
                               host_adv, has_market.astype(float)])
    r7 = run_cv(X_best, y, "Exp-07: Market + WFE + Glicko-2 (best blend, C=0.1)", C=0.1)
    results["exp07"] = r7
    print(f"\n[07] {r7['name']}")
    print(f"     LL={r7['log_loss_mean']:.4f}±{r7['log_loss_std']:.4f}  acc={r7['accuracy']:.3f}  Δ={r7['delta_vs_baseline']:+.4f}")

    # Exp-08: C-sweep for best market model
    best_ll, best_C, best_r = 9999, 0.1, None
    for C in [0.01, 0.05, 0.1, 0.5, 1.0, 5.0]:
        r = run_cv(X_best, y, f"C={C}", C=C)
        if r["log_loss_mean"] < best_ll:
            best_ll = r["log_loss_mean"]
            best_C = C
            best_r = r
    best_r["name"] = f"Exp-08: Market + WFE + Glicko-2 (best C={best_C} from sweep)"
    results["exp08"] = best_r
    print(f"\n[08] {best_r['name']}")
    print(f"     LL={best_r['log_loss_mean']:.4f}±{best_r['log_loss_std']:.4f}  acc={best_r['accuracy']:.3f}  Δ={best_r['delta_vs_baseline']:+.4f}")

    # ── Summary ────────────────────────────────────────────────────────────────
    print("\n" + "="*90)
    print(f"{'Experiment':<60} {'LL mean':>8} {'±std':>7} {'acc':>6} {'Δbaseline':>10}")
    print("-"*90)
    for k, r in results.items():
        ll = r.get("log_loss_mean") or r.get("log_loss")
        std = r.get("log_loss_std") or r.get("log_loss_cv_std") or 0
        print(f"{r['name']:<60} {ll:>8.4f} {std:>7.4f} {r['accuracy']:>6.3f} {r['delta_vs_baseline']:>+10.4f}")
    print(f"{'Elo baseline (Wave-1 reported)':<60} {'0.8337':>8}")
    print("="*90)

    # Identify best result
    best_name = min(results, key=lambda k: results[k].get("log_loss_mean") or results[k].get("log_loss"))
    best = results[best_name]
    best_ll_val = best.get("log_loss_mean") or best.get("log_loss")
    verdict = "GREEN" if best_ll_val < ELO_BASELINE - 0.01 else ("FLAT" if best_ll_val < ELO_BASELINE + 0.01 else "RED")
    print(f"\nBest result: {best['name']}")
    print(f"  LL = {best_ll_val:.4f}  Δ = {best['delta_vs_baseline']:+.4f}  Verdict: {verdict}")

    # ── Save artifacts ─────────────────────────────────────────────────────────
    print("\nSaving artifacts...")
    elapsed = time.time() - t0

    # 1. metrics.json
    metrics = {
        "description": "Wave-2 Market & Alternative Signals experiments",
        "elo_baseline": ELO_BASELINE,
        "n_matches": len(merged),
        "n_with_market_odds": int(has_market.sum()),
        "cv_protocol": f"RepeatedStratifiedKFold({N_SPLITS} folds x {N_REPEATS} repeats, seed {SEED})",
        "elapsed_seconds": round(elapsed, 1),
        "experiments": {}
    }
    for k, r in results.items():
        entry = {k2: v for k2, v in r.items() if k2 != "oof_probs" and k2 != "classes"}
        metrics["experiments"][k] = entry
    metrics["best_experiment"] = best_name
    metrics["verdict"] = verdict

    with open(ARTIFACTS_DIR / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"  metrics.json saved")

    # 2. per_match_oof_probs.csv  (best model's OOF probabilities)
    best_oof = best["oof_probs"]
    best_classes = best["classes"]
    oof_df = merged[["match_id", "home_team_name", "away_team_name", "date", "label",
                      "home_elo", "away_elo", "pm_H", "pm_D", "pm_A"]].copy()
    # Map class order → A, D, H
    class_idx = {c: i for i, c in enumerate(best_classes)}
    for cls in ["A", "D", "H"]:
        oof_df[f"oof_p_{cls}"] = best_oof[:, class_idx.get(cls, 0)]
    oof_df.to_csv(ARTIFACTS_DIR / "per_match_oof_probs.csv", index=False)
    print(f"  per_match_oof_probs.csv saved ({len(oof_df)} rows)")

    # 3. market_probs_all.csv — all market probs used as features
    mkt_df = merged[["match_id", "home_team_name", "away_team_name", "date", "label"]].copy()
    mkt_df["pm_H"] = pm_norm[:, 0]
    mkt_df["pm_D"] = pm_norm[:, 1]
    mkt_df["pm_A"] = pm_norm[:, 2]
    mkt_df["has_real_market"] = has_market.astype(int)
    mkt_df.to_csv(ARTIFACTS_DIR / "market_probs_all.csv", index=False)
    print(f"  market_probs_all.csv saved")

    # 4. alt_ratings.csv
    alt_df.to_csv(ARTIFACTS_DIR / "alt_ratings.csv")
    print(f"  alt_ratings.csv saved")

    # 5. run.json
    run_info = {
        "command": "python3 src/run_all.py",
        "data_source": "https://github.com/boxwheel/wc2026-trees-study (canonical)",
        "odds_source": "https://github.com/amirdaraee/world-cup-predictions (Polymarket p_market)",
        "alt_ratings_source": "international_results.csv (49,405 matches through 2026-06-10)",
        "python_version": "3.12",
        "sklearn_version": "latest",
        "seed": SEED,
        "n_splits": N_SPLITS,
        "n_repeats": N_REPEATS,
        "cutoff_date_for_alt_ratings": "2026-06-10",
        "n_matches_with_market_odds": int(has_market.sum()),
        "elapsed_seconds": round(elapsed, 1),
    }
    with open(ARTIFACTS_DIR / "run.json", "w") as f:
        json.dump(run_info, f, indent=2)
    print(f"  run.json saved")

    return results, merged, best


if __name__ == "__main__":
    results, merged, best = main()
