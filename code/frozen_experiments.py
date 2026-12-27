"""
Stage B: imbalance-handling experiments on frozen MobileNetV2 features (outline 4.3-4.4, 5.3).

For each split protocol (subject-level vs. the notebook's image-level) and each seed:
  heads  : logistic regression (+/- balanced), MLP head from outline 4.2 trained with
           cross-entropy, CE + class weights, focal loss, focal + class weights
  decode : argmax, and per-class F1-calibrated thresholds fitted on validation
  metrics: accuracy, balanced accuracy, macro-F1, per-class ROC-AUC / PR-AUC,
           subject-level majority-vote balanced accuracy, subject-bootstrap 95% CIs

Usage:
  python frozen_experiments.py --features features.npz --out_dir results/frozen --seeds 0 1 2 3 4
"""

import argparse
import json
import os
import time

import numpy as np
import pandas as pd

from oasis_pipeline import (CLASSES, subject_split, image_split, class_weights,
                            sparse_focal_loss, calibrate_thresholds, predict_thresholded,
                            metrics, bootstrap_ci, mcnemar)

HEADS = ["logreg", "logreg_balanced", "mlp_ce", "mlp_ce_cw", "mlp_focal", "mlp_focal_cw"]


def standardize(xtr, *others):
    mu, sd = xtr.mean(0), xtr.std(0) + 1e-6
    return [(xtr - mu) / sd] + [(o - mu) / sd for o in others]


def fit_mlp(xtr, ytr, xva, yva, loss_kind, use_cw, seed, args):
    import tensorflow as tf
    from tensorflow.keras import layers, regularizers
    tf.keras.utils.set_random_seed(seed)
    n = len(CLASSES)
    if loss_kind == "focal":
        alpha = class_weights(ytr, n)
        loss = sparse_focal_loss((alpha / alpha.sum() * n).tolist(), gamma=args.gamma)
    else:
        loss = "sparse_categorical_crossentropy"
    cw = class_weights(ytr, n, boost_rarest=args.rare_boost) if use_cw else None
    l2 = regularizers.l2(1e-4)
    model = tf.keras.Sequential([
        layers.Input((xtr.shape[1],)),
        layers.Dropout(0.5),
        layers.Dense(256, activation="relu", kernel_regularizer=l2),
        layers.Dropout(0.4),
        layers.Dense(128, activation="relu", kernel_regularizer=l2),
        layers.Dropout(0.3),
        layers.Dense(n, activation="softmax"),
    ])
    model.compile(tf.keras.optimizers.Adam(1e-3), loss=loss, metrics=["accuracy"])
    h = model.fit(xtr, ytr, validation_data=(xva, yva), epochs=args.epochs, batch_size=256,
                  class_weight={i: float(w) for i, w in enumerate(cw)} if cw is not None else None,
                  callbacks=[tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=5,
                                                              restore_best_weights=True)],
                  verbose=0)
    return model.predict(xva, verbose=0, batch_size=2048), model, h.history


def subject_vote(y, p, subjects):
    """Subject-level decision: average slice probabilities per subject, then argmax."""
    df = pd.DataFrame(p).assign(y=y, s=subjects)
    g = df.groupby("s")
    ps = g[list(range(p.shape[1]))].mean().to_numpy()
    ys = g["y"].first().to_numpy()
    return ys, ps


def run(args):
    d = np.load(args.features, allow_pickle=True)
    X, y, subj = d["X"], d["y"], d["subject"]
    base = pd.DataFrame({"label": y, "subject": subj, "path": d["path"]})
    os.makedirs(args.out_dir, exist_ok=True)
    rows, tests, curves = [], [], {}
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score, f1_score, confusion_matrix

    for protocol in args.protocols:
        for seed in args.seeds:
            sp = subject_split(base, seed) if protocol == "subject" else image_split(base, seed)
            idx = {s: np.where(sp["split"].to_numpy() == s)[0] for s in ["train", "val", "test"]}
            shared = len(set(subj[idx["train"]]) & set(subj[idx["test"]]))
            counts = {s: np.bincount(y[idx[s]], minlength=4).tolist() for s in idx}
            subj_counts = {s: [int(len(set(subj[idx[s]][y[idx[s]] == c]))) for c in range(4)]
                           for s in idx}
            print(f"\n[{protocol} seed={seed}] images {counts} subjects {subj_counts} "
                  f"shared train/test subjects={shared}", flush=True)
            xtr, xva, xte = standardize(X[idx["train"]], X[idx["val"]], X[idx["test"]])
            ytr, yva, yte = y[idx["train"]], y[idx["val"]], y[idx["test"]]
            gte = subj[idx["test"]]
            preds = {}
            for head in args.heads:
                t0 = time.time()
                if head.startswith("logreg"):
                    clf = LogisticRegression(max_iter=2000, C=0.1,
                                             class_weight="balanced" if head.endswith("balanced") else None)
                    clf.fit(xtr, ytr)
                    pva, pte = clf.predict_proba(xva), clf.predict_proba(xte)
                else:
                    loss_kind = "focal" if "focal" in head else "ce"
                    pva, model, _ = fit_mlp(xtr, ytr, xva, yva, loss_kind, head.endswith("_cw"),
                                            seed, args)
                    pte = model.predict(xte, verbose=0, batch_size=2048)
                secs = time.time() - t0
                thr = calibrate_thresholds(pva, yva)
                for decode, yhat in [("argmax", np.argmax(pte, 1)),
                                     ("thresholded", predict_thresholded(pte, thr))]:
                    m = metrics(yte, yhat, pte)
                    lo, hi = bootstrap_ci(yte, yhat, gte, balanced_accuracy_score, args.n_boot, seed)
                    ys, ps = subject_vote(yte, pte if decode == "argmax" else pte / thr, gte)
                    m["subject_balanced_accuracy"] = balanced_accuracy_score(ys, ps.argmax(1))
                    m["n_test_subjects"] = len(ys)
                    rows.append({"protocol": protocol, "seed": seed, "head": head, "decode": decode,
                                 **m, "bal_acc_ci_low": lo, "bal_acc_ci_high": hi,
                                 "fit_seconds": round(secs, 1),
                                 "shared_train_test_subjects": shared,
                                 "thresholds": json.dumps(np.round(thr, 2).tolist()) if decode == "thresholded" else ""})
                    key = f"{protocol}|{seed}|{head}|{decode}"
                    preds[f"{head}|{decode}"] = yhat
                    cm = confusion_matrix(yte, yhat, labels=range(4))
                    curves[key] = {"cm": cm.tolist()}
                if seed == args.seeds[0]:
                    np.savez_compressed(os.path.join(args.out_dir, f"probs_{protocol}_s{seed}_{head}.npz"),
                                        p=pte, y=yte, subject=gte, thr=thr)
                print(f"  {head:16s} bal_acc argmax={rows[-2]['balanced_accuracy']:.3f} "
                      f"thr={rows[-1]['balanced_accuracy']:.3f} macroF1={rows[-2]['macro_f1']:.3f}/"
                      f"{rows[-1]['macro_f1']:.3f} ({secs:.0f}s)", flush=True)
            keys = list(preds)
            for i in range(len(keys)):
                for j in range(i + 1, len(keys)):
                    tests.append({"protocol": protocol, "seed": seed, "a": keys[i], "b": keys[j],
                                  **mcnemar(yte, preds[keys[i]], preds[keys[j]])})
            pd.DataFrame(rows).to_csv(os.path.join(args.out_dir, "frozen_results_per_seed.csv"), index=False)

    res = pd.DataFrame(rows)
    pd.DataFrame(tests).to_csv(os.path.join(args.out_dir, "mcnemar_tests.csv"), index=False)
    with open(os.path.join(args.out_dir, "confusion_matrices.json"), "w") as f:
        json.dump(curves, f)
    num = ["accuracy", "balanced_accuracy", "macro_f1", "subject_balanced_accuracy"] + \
          [c for c in res.columns if c.startswith(("roc_auc", "pr_auc"))]
    agg = res.groupby(["protocol", "head", "decode"])[num].agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg.reset_index().to_csv(os.path.join(args.out_dir, "frozen_results_summary.csv"), index=False)
    print(agg[["balanced_accuracy_mean", "balanced_accuracy_std", "macro_f1_mean",
               "subject_balanced_accuracy_mean"]].to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True)
    ap.add_argument("--out_dir", default="results/frozen")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--protocols", nargs="+", default=["subject", "image"])
    ap.add_argument("--heads", nargs="+", default=HEADS)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--gamma", type=float, default=2.0)
    ap.add_argument("--rare_boost", type=float, default=1.5)
    ap.add_argument("--n_boot", type=int, default=500)
    run(ap.parse_args())
