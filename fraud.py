""" this project is about much money can a fraud model save? Put creditcard.csv in data/ and run this file."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).parent
DATA = HERE / "data" / "creditcard.csv"
REVIEW_COST = 5.0  # assumed cost of checking one alert, change it and see what happens

MODELS = {
    "logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    "boosted trees": HistGradientBoostingClassifier(
        # l2 matters: without it the scores blow up to exactly 0 or 1 on data this imbalanced
        learning_rate=0.05, max_iter=200, l2_regularization=10, early_stopping=False, random_state=0),
}


def cost(flag, is_fraud, amount):
    """Money lost to missed fraud plus the cost of checking alerts."""
    return amount[is_fraud & ~flag].sum() + REVIEW_COST * flag.sum()


def best_cutoff(prob, is_fraud, amount):
    """The probability cutoff with the lowest cost."""
    # try 400 alert volumes, finest among the few riskiest; inf means flag nothing
    cutoffs = np.append(np.quantile(prob, 1 - np.geomspace(1e-5, 1, 400), method="higher"), np.inf)
    return min(cutoffs, key=lambda c: cost(prob >= c, is_fraud, amount))


def main():
    if not DATA.exists():
        sys.exit(f"Missing {DATA}\nDownload creditcard.csv from "
                 "https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud and put it there.")
    df = pd.read_csv(DATA).sort_values("Time")
    # split by time: learn from the past, choose the cutoff, then test on the future
    a, b = int(len(df) * 0.6), int(len(df) * 0.8)
    train, valid, test = df.iloc[:a], df.iloc[a:b], df.iloc[b:]
    features = [c for c in df.columns if c not in ("Class", "Time")]

    def unpack(part):
        return part[features], part["Class"].to_numpy() == 1, part["Amount"].to_numpy()

    x_train, y_train, _ = unpack(train)
    x_valid, y_valid, amt_valid = unpack(valid)
    x_test, y_test, amt_test = unpack(test)

    results = {}
    for name, model in MODELS.items():
        model.fit(x_train, y_train)
        p_valid = model.predict_proba(x_valid)[:, 1]
        cutoff = best_cutoff(p_valid, y_valid, amt_valid)
        results[name] = (cost(p_valid >= cutoff, y_valid, amt_valid),
                         cutoff, model.predict_proba(x_test)[:, 1])

    no_model = amt_test[y_test].sum()
    print(f"Test period: {len(test):,} transactions, {y_test.sum()} frauds worth {no_model:,.0f}\n")
    print(f"{'model':22}{'cutoff':>8}{'alerts':>8}{'precision':>11}{'recall':>8}{'PR AUC':>8}{'saved':>10}")
    for name, (_, cutoff, prob) in results.items():
        flag = prob >= cutoff
        caught = (flag & y_test).sum()
        print(f"{name:22}{cutoff:8.4f}{flag.sum():8}{caught / max(flag.sum(), 1):11.1%}"
              f"{caught / max(y_test.sum(), 1):8.1%}{average_precision_score(y_test, prob):8.3f}"
              f"{no_model - cost(flag, y_test, amt_test):10,.0f}")

    best = min(results, key=lambda n: results[n][0])  # chosen before looking at the test period
    prob = results[best][2]
    cutoffs = np.geomspace(1e-5, 0.999, 200)
    plt.plot(cutoffs, [no_model - cost(prob >= c, y_test, amt_test) for c in cutoffs])
    plt.axvline(results[best][1], linestyle="--", color="black", label="chosen cutoff")
    plt.axvline(0.5, linestyle=":", color="gray", label="default 0.5")
    plt.xscale("log")
    plt.ylim(-no_model, no_model)  # very low cutoffs lose so much they would flatten the rest
    plt.title(f"Money saved on the test period ({best})")
    plt.xlabel("probability cutoff")
    plt.ylabel("saved")
    plt.legend()
    plt.tight_layout()
    plt.savefig(HERE / "savings.png", dpi=120)
    print(f"\nBest model on the validation period: {best}")
    plt.show()


if __name__ == "__main__":
    # self-check: flag nothing loses the fraud amount, flagging it costs one review
    y, amt = np.array([True, False]), np.array([100.0, 20.0])
    assert cost(np.array([False, False]), y, amt) == 100
    assert cost(np.array([True, False]), y, amt) == REVIEW_COST
    assert best_cutoff(np.array([0.9, 0.1]), y, amt) == 0.9
    main()
