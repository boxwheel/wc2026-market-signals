"""
Data preparation for WC2026 Market & Alternative Signals workstream.
Merges canonical dataset with pre-match market odds and computes features.
"""
import pandas as pd
import numpy as np
import json
from pathlib import Path

DATA_DIR = Path.home() / "research" / "fifa_data"
ODDS_PATH = Path("/tmp/world-cup-predictions/data/wc26_predictions.json")

HOSTS = {"Mexico", "USA", "United States", "Canada"}


def load_canonical():
    """Load the 64 completed WC-2026 group-stage matches with team features."""
    md = pd.read_csv(DATA_DIR / "matches_detailed.csv")
    teams = pd.read_csv(DATA_DIR / "teams.csv")
    completed = md[md["status"] == "Completed"].copy()

    # Create team lookup by name and fifa_code
    t = teams.set_index("team_name")

    # Merge home team features
    completed = completed.merge(
        teams[["team_name", "elo_rating", "fifa_ranking_pre_tournament", "confederation", "group_letter", "fifa_code"]],
        left_on="home_team_name", right_on="team_name", how="left", suffixes=("", "_home")
    ).rename(columns={
        "elo_rating": "home_elo", "fifa_ranking_pre_tournament": "home_rank",
        "confederation": "home_conf", "group_letter": "home_group",
        "fifa_code": "home_code"
    })

    # Merge away team features
    completed = completed.merge(
        teams[["team_name", "elo_rating", "fifa_ranking_pre_tournament", "confederation", "group_letter", "fifa_code"]],
        left_on="away_team_name", right_on="team_name", how="left", suffixes=("", "_away")
    ).rename(columns={
        "elo_rating": "away_elo", "fifa_ranking_pre_tournament": "away_rank",
        "confederation": "away_conf", "group_letter": "away_group",
        "fifa_code": "away_code"
    })

    # Label: H, D, A
    completed["label"] = "D"
    completed.loc[completed["home_score"] > completed["away_score"], "label"] = "H"
    completed.loc[completed["home_score"] < completed["away_score"], "label"] = "A"

    # Host flag
    completed["home_is_host"] = completed["home_team_name"].isin(HOSTS).astype(int)
    completed["away_is_host"] = completed["away_team_name"].isin(HOSTS).astype(int)

    return completed.reset_index(drop=True)


def load_market_odds():
    """Load pre-match market (Polymarket) 1X2 odds from wc26_predictions."""
    with open(ODDS_PATH) as f:
        pred = json.load(f)

    rows = []
    for m in pred["group_matches"]:
        row = {
            "match_id_pred": m["match_id"],
            "pred_home": m["home"],
            "pred_away": m["away"],
            "pred_date": m["date_utc"][:10],
        }
        if isinstance(m.get("p_market"), dict):
            row["pm_H"] = m["p_market"]["H"]
            row["pm_D"] = m["p_market"]["D"]
            row["pm_A"] = m["p_market"]["A"]
        else:
            row["pm_H"] = row["pm_D"] = row["pm_A"] = None

        if isinstance(m.get("p_model"), dict):
            row["pmod_H"] = m["p_model"]["H"]
            row["pmod_D"] = m["p_model"]["D"]
            row["pmod_A"] = m["p_model"]["A"]

        rows.append(row)
    return pd.DataFrame(rows)


# Name normalization for matching
NAME_MAP = {
    "United States": "USA",
    "Czech Republic": "Czechia",
    "DR Congo": "Congo DR",
    "Cape Verde": "Cabo Verde",
    "Iran": "IR Iran",
    "Turkey": "Türkiye",
    "Ivory Coast": "Côte d'Ivoire",
}


def normalize_name(n):
    return NAME_MAP.get(n, n)


def merge_datasets(canonical, market):
    """Merge canonical data with market odds by team names (date unreliable due to UTC shift)."""
    market = market.copy()
    market["pred_home_norm"] = market["pred_home"].apply(normalize_name)
    market["pred_away_norm"] = market["pred_away"].apply(normalize_name)

    # Primary merge: home vs home, away vs away
    merged = canonical.merge(
        market[["pred_home_norm", "pred_away_norm",
                "pm_H", "pm_D", "pm_A", "pmod_H", "pmod_D", "pmod_A"]],
        left_on=["home_team_name", "away_team_name"],
        right_on=["pred_home_norm", "pred_away_norm"],
        how="left"
    )

    # Secondary pass: fill unmatched by trying swapped home/away (some predictions flip order)
    missing_mask = merged["pm_H"].isna()
    swapped = canonical[missing_mask].merge(
        market[["pred_home_norm", "pred_away_norm",
                "pm_H", "pm_D", "pm_A", "pmod_H", "pmod_D", "pmod_A"]],
        left_on=["away_team_name", "home_team_name"],  # swap
        right_on=["pred_home_norm", "pred_away_norm"],
        how="left"
    )
    # When swapped, H <-> A probs need to be swapped too
    for col in ["pm_H", "pm_D", "pm_A", "pmod_H", "pmod_D", "pmod_A"]:
        merged.loc[missing_mask, col] = swapped[col].values
    # Swap H/A for reversed matches
    has_swap = missing_mask & merged["pm_H"].notna()
    merged.loc[has_swap, ["pm_H", "pm_A"]] = merged.loc[has_swap, ["pm_A", "pm_H"]].values
    merged.loc[has_swap, ["pmod_H", "pmod_A"]] = merged.loc[has_swap, ["pmod_A", "pmod_H"]].values

    print(f"Merged: {len(merged)} rows, {merged['pm_H'].notna().sum()} with market odds")
    return merged


def build_features(df):
    """Build feature matrix from merged data."""
    f = pd.DataFrame()

    # Elo features
    f["elo_diff"] = df["home_elo"] - df["away_elo"]
    f["home_elo"] = df["home_elo"]
    f["away_elo"] = df["away_elo"]

    # Rank features (lower rank = better; flip sign so positive = home stronger)
    f["rank_diff"] = -(df["home_rank"] - df["away_rank"])
    f["home_rank"] = df["home_rank"]
    f["away_rank"] = df["away_rank"]

    # Host advantage
    f["host_adv"] = df["home_is_host"] - df["away_is_host"]
    f["home_is_host"] = df["home_is_host"]
    f["away_is_host"] = df["away_is_host"]

    # Market probabilities (if available)
    f["pm_H"] = df["pm_H"]
    f["pm_D"] = df["pm_D"]
    f["pm_A"] = df["pm_A"]

    # Model probabilities (Dixon-Coles model from wc26_predictions)
    f["pmod_H"] = df.get("pmod_H", np.nan)
    f["pmod_D"] = df.get("pmod_D", np.nan)
    f["pmod_A"] = df.get("pmod_A", np.nan)

    # Market log-odds (with fallback to Elo-derived)
    for col in ["pm_H", "pm_D", "pm_A"]:
        f[f"logit_{col}"] = np.log(f[col].clip(0.01, 0.99) / (1 - f[col].clip(0.01, 0.99)))

    # Blended: market where available, else Elo-based
    f["has_market"] = df["pm_H"].notna().astype(int)

    return f


if __name__ == "__main__":
    canonical = load_canonical()
    market = load_market_odds()
    merged = merge_datasets(canonical, market)
    features = build_features(merged)
    print("\nFeature sample:")
    print(features[["elo_diff", "rank_diff", "host_adv", "pm_H", "pm_D", "pm_A", "has_market"]].head(10))
    print(f"\nLabel distribution:\n{merged['label'].value_counts()}")
    print(f"\nMatches with market odds: {features['has_market'].sum()}/64")
