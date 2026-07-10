"""Train the in-game win-probability model.

Trains XGBoost on the extracted corpus states against a gold+time logistic
baseline. Split is by match (never by row) so states from one game can't
leak across the train/test boundary. The number that matters most is
calibration: when the model says 70%, blue should win 70% of the time.
"""

import hashlib

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss
from xgboost import XGBClassifier

FEATURES = [
    "minute",
    "gold_diff",
    "xp_diff",
    "level_diff",
    "kills_diff",
    "towers_diff",
    "dragons_diff",
    "barons_diff",
    "heralds_diff",
    "inhibs_diff",
]

TEST_FRACTION = 0.2


def match_split(df):
    """Deterministic per-match hash split: same match always lands on the same side."""
    def in_test(match_id):
        h = int(hashlib.sha256(match_id.encode()).hexdigest(), 16)
        return (h % 1000) < TEST_FRACTION * 1000

    test_mask = df["match_id"].map(in_test)
    return df[~test_mask], df[test_mask]


def ece(y_true, y_prob, bins=10):
    """Expected calibration error + per-bin reliability rows."""
    edges = np.linspace(0, 1, bins + 1)
    total = len(y_prob)
    err = 0.0
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (y_prob >= lo) & (y_prob < hi if hi < 1 else y_prob <= hi)
        n = mask.sum()
        if n == 0:
            continue
        predicted = y_prob[mask].mean()
        actual = y_true[mask].mean()
        err += (n / total) * abs(predicted - actual)
        rows.append((lo, hi, n, predicted, actual))
    return err, rows


def report(name, y_true, y_prob):
    acc = accuracy_score(y_true, y_prob >= 0.5)
    ll = log_loss(y_true, y_prob)
    e, _ = ece(y_true, y_prob)
    print(f"{name:<28} accuracy {acc:.3f} | log loss {ll:.3f} | ECE {e:.3f}")


def train(features_path, model_out):
    df = pd.read_csv(features_path)
    train_df, test_df = match_split(df)
    print(
        f"{df['match_id'].nunique()} matches, {len(df)} states "
        f"({len(train_df)} train / {len(test_df)} test, split by match)"
    )

    X_tr, y_tr = train_df[FEATURES], train_df["blue_win"]
    X_te, y_te = test_df[FEATURES], test_df["blue_win"]

    baseline = LogisticRegression().fit(
        train_df[["minute", "gold_diff"]], y_tr
    )
    base_prob = baseline.predict_proba(test_df[["minute", "gold_diff"]])[:, 1]
    report("baseline (gold+time logit)", y_te.values, base_prob)

    model = XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
    ).fit(X_tr, y_tr)
    prob = model.predict_proba(X_te)[:, 1]
    report("xgboost (all features)", y_te.values, prob)

    print("\ncalibration (xgboost):")
    _, rows = ece(y_te.values, prob)
    for lo, hi, n, predicted, actual in rows:
        print(
            f"  {lo:.1f}-{hi:.1f}: predicted {predicted:.2f} vs actual {actual:.2f} "
            f"({n} states)"
        )

    print("\naccuracy by phase (xgboost):")
    for lo, hi in ((0, 10), (10, 20), (20, 30), (30, 200)):
        mask = (test_df["minute"] >= lo) & (test_df["minute"] < hi)
        if mask.sum() == 0:
            continue
        acc = accuracy_score(y_te[mask], prob[mask.values] >= 0.5)
        label = f"{lo}-{hi if hi < 200 else '+'} min"
        print(f"  {label:<12} {acc:.3f} ({mask.sum()} states)")

    model.save_model(model_out)
    print(f"\nmodel saved to {model_out}")
