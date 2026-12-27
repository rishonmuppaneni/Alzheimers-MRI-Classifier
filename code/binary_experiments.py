"""
Stage B2: supplementary binary task (Non-Demented, CDR 0 vs. any dementia, CDR >= 0.5)
on the frozen MobileNetV2 features, under subject-level and image-level splits.

The 4-class test set holds a single Moderate-Dementia subject (the dataset has only two),
so the binary task gives a statistically steadier estimate of what the slice features carry.

Usage: python binary_experiments.py --features features.npz --out_dir results/binary
"""

import argparse
import os

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, f1_score

from oasis_pipeline import subject_split, image_split, bootstrap_ci
from frozen_experiments import standardize


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True)
    ap.add_argument("--out_dir", default="results/binary")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    a = ap.parse_args()
    d = np.load(a.features, allow_pickle=True)
    X, y4, subj = d["X"], d["y"], d["subject"]
    yb = (y4 > 0).astype(int)
    base = pd.DataFrame({"label": y4, "subject": subj})
    os.makedirs(a.out_dir, exist_ok=True)
    rows = []
    for proto in ["subject", "image"]:
        for seed in a.seeds:
            sp = subject_split(base, seed) if proto == "subject" else image_split(base, seed)
            s = sp["split"].to_numpy()
            tr, va, te = (np.where(s == k)[0] for k in ["train", "val", "test"])
            xtr, xva, xte = standardize(X[tr], X[va], X[te])
            clf = LogisticRegression(max_iter=2000, C=0.1, class_weight="balanced").fit(xtr, yb[tr])
            pva, pte = clf.predict_proba(xva)[:, 1], clf.predict_proba(xte)[:, 1]
            # decision threshold maximising validation balanced accuracy
            grid = np.linspace(0.05, 0.95, 91)
            t = grid[np.argmax([balanced_accuracy_score(yb[va], pva >= g) for g in grid])]
            yhat = (pte >= t).astype(int)
            g = subj[te]
            sdf = pd.DataFrame({"p": pte, "y": yb[te], "s": g}).groupby("s").agg(p=("p", "mean"), y=("y", "first"))
            lo, hi = bootstrap_ci(yb[te], yhat, g, balanced_accuracy_score, 500, seed)
            rows.append({"protocol": proto, "seed": seed, "threshold": t,
                         "slice_auc": roc_auc_score(yb[te], pte),
                         "slice_balanced_accuracy": balanced_accuracy_score(yb[te], yhat),
                         "slice_f1_demented": f1_score(yb[te], yhat),
                         "bal_acc_ci_low": lo, "bal_acc_ci_high": hi,
                         "subject_auc": roc_auc_score(sdf.y, sdf.p),
                         "subject_balanced_accuracy": balanced_accuracy_score(sdf.y, sdf.p >= t),
                         "n_test_subjects": len(sdf), "n_test_demented_subjects": int(sdf.y.sum())})
            print(rows[-1], flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(a.out_dir, "binary_results_per_seed.csv"), index=False)
    agg = res.groupby("protocol").agg(["mean", "std"]).drop(columns=["seed"], level=0)
    agg.columns = [f"{x}_{y}" for x, y in agg.columns]
    agg.reset_index().to_csv(os.path.join(a.out_dir, "binary_results_summary.csv"), index=False)
    print(agg.T.to_string())


if __name__ == "__main__":
    main()
