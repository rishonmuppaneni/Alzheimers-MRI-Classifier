"""
Build manuscript tables, the statistical-analysis CSV and the results workbook from saved
outputs in results/. Every number in the paper's tables comes from here.

Usage: python make_tables.py --results ../results --out ../tables
"""

import argparse
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

HEAD_LABEL = {"logreg": "Logistic regression", "logreg_balanced": "Logistic regression (balanced)",
              "mlp_ce": "MLP head, CE", "mlp_ce_cw": "MLP head, CE + class weights",
              "mlp_focal": "MLP head, focal", "mlp_focal_cw": "MLP head, focal + class weights"}


def pm(m, s, d=3):
    return f"{m:.{d}f} $\\pm$ {s:.{d}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="../results")
    ap.add_argument("--out", default="../tables")
    a = ap.parse_args()
    R = a.results
    os.makedirs(a.out, exist_ok=True)
    numbers = {}

    # ---------- dataset table ----------
    idx = pd.read_csv(os.path.join(R, "features_mobilenetv2_224_index.csv"))
    ds = idx.groupby("cls").agg(images=("path", "size"), subjects=("subject", "nunique"),
                                scans=("scan", "nunique"))
    ds = ds.loc[["Non Demented", "Very mild Dementia", "Mild Dementia", "Moderate Dementia"]]
    ds.to_csv(os.path.join(a.out, "dataset_summary.csv"))
    numbers["dataset"] = {k: {kk: int(vv) for kk, vv in v.items()} for k, v in ds.to_dict("index").items()}
    lines = [r"\begin{tabular}{lrrr}", r"\toprule", r"Class (CDR) & Subjects & Scans & Slices \\", r"\midrule"]
    cdr = {"Non Demented": "0", "Very mild Dementia": "0.5", "Mild Dementia": "1", "Moderate Dementia": "2"}
    for c, r in ds.iterrows():
        lines.append(f"{c} ({cdr[c]}) & {r.subjects} & {r.scans} & {r.images:,} \\\\")
    lines += [r"\midrule", f"Total & {ds.subjects.sum()} & {ds.scans.sum()} & {ds.images.sum():,} \\\\",
              r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(a.out, "tab_dataset.tex"), "w").write("\n".join(lines))

    # ---------- frozen-head results (subject-level, 5 splits) ----------
    ps = pd.read_csv(os.path.join(R, "frozen_subject", "frozen_results_per_seed.csv"))
    g = ps.groupby(["head", "decode"])
    summ = g[["accuracy", "balanced_accuracy", "macro_f1", "subject_balanced_accuracy",
              "roc_auc[Non Demented]", "roc_auc[Very mild Dementia]", "roc_auc[Mild Dementia]",
              "roc_auc[Moderate Dementia]"]].agg(["mean", "std"])
    lines = [r"\begin{tabular}{llcccc}", r"\toprule",
             r"Head & Decoding & Acc. & Bal. acc. & Macro-F1 & Subj. bal. acc. \\", r"\midrule"]
    for h in HEAD_LABEL:
        for dec in ["argmax", "thresholded"]:
            if (h, dec) not in summ.index:
                continue
            r = summ.loc[(h, dec)]
            lines.append(f"{HEAD_LABEL[h] if dec == 'argmax' else ''} & {'argmax' if dec == 'argmax' else 'calibrated'} & "
                         f"{pm(r[('accuracy', 'mean')], r[('accuracy', 'std')])} & "
                         f"{pm(r[('balanced_accuracy', 'mean')], r[('balanced_accuracy', 'std')])} & "
                         f"{pm(r[('macro_f1', 'mean')], r[('macro_f1', 'std')])} & "
                         f"{pm(r[('subject_balanced_accuracy', 'mean')], r[('subject_balanced_accuracy', 'std')])} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(a.out, "tab_frozen.tex"), "w").write("\n".join(lines))
    flat = summ.copy()
    flat.columns = [f"{x}_{y}" for x, y in flat.columns]
    flat = flat.reset_index()
    flat.to_csv(os.path.join(a.out, "frozen_subject_summary.csv"), index=False)
    numbers["frozen_subject"] = flat.round(4).to_dict("records")

    # majority-class rate on the test splits
    maj = []
    for seed in sorted(ps.seed.unique()):
        npz = os.path.join(R, "frozen_subject", f"probs_subject_s{seed}_mlp_ce.npz")
        if os.path.exists(npz):
            y = np.load(npz, allow_pickle=True)["y"]
            maj.append(float((y == 0).mean()))
    numbers["test_majority_rate_seed0"] = maj

    # ---------- paired statistics across the 5 subject-level splits ----------
    rows = []
    base = ps[(ps["head"] == "mlp_ce") & (ps.decode == "argmax")].set_index("seed")
    for h in ["mlp_ce_cw", "mlp_focal", "mlp_focal_cw", "logreg_balanced"]:
        for metric in ["balanced_accuracy", "macro_f1", "subject_balanced_accuracy"]:
            other = ps[(ps["head"] == h) & (ps.decode == "argmax")].set_index("seed")
            diff = (other[metric] - base[metric]).dropna()
            t = stats.ttest_rel(other.loc[diff.index, metric], base.loc[diff.index, metric])
            rows.append({"comparison": f"{h} vs mlp_ce (argmax)", "metric": metric,
                         "n_splits": len(diff), "mean_diff": diff.mean(), "sd_diff": diff.std(),
                         "wins": int((diff > 0).sum()), "paired_t": t.statistic, "p_value": t.pvalue})
    for h in HEAD_LABEL:
        am = ps[(ps["head"] == h) & (ps.decode == "argmax")].set_index("seed")["balanced_accuracy"]
        th = ps[(ps["head"] == h) & (ps.decode == "thresholded")].set_index("seed")["balanced_accuracy"]
        d = th - am
        t = stats.ttest_rel(th, am)
        rows.append({"comparison": f"{h}: calibrated vs argmax", "metric": "balanced_accuracy",
                     "n_splits": len(d), "mean_diff": d.mean(), "sd_diff": d.std(),
                     "wins": int((d > 0).sum()), "paired_t": t.statistic, "p_value": t.pvalue})
    st = pd.DataFrame(rows)
    st.to_csv(os.path.join(a.out, "Statistical_Analysis.csv"), index=False)
    numbers["paired_stats"] = st.round(4).to_dict("records")

    # ---------- leakage table ----------
    leak = []
    pi_path = os.path.join(R, "frozen_image", "frozen_results_per_seed.csv")
    pi = pd.read_csv(pi_path) if os.path.exists(pi_path) else ps.iloc[0:0]
    for h in ["logreg_balanced", "mlp_ce", "mlp_focal_cw"]:
        for proto, df in [("subject", ps), ("image", pi)]:
            d = df[(df["head"] == h) & (df.decode == "argmax")]
            if len(d):
                leak.append({"model": HEAD_LABEL[h] + " (frozen, full data)", "protocol": proto,
                             "n_splits": len(d), "accuracy": d.accuracy.mean(),
                             "balanced_accuracy": d.balanced_accuracy.mean(),
                             "balanced_accuracy_sd": d.balanced_accuracy.std(),
                             "macro_f1": d.macro_f1.mean()})
    for sub, name, label in [("finetune", "mobilenet_ce", "MobileNetV2 fine-tuned, CE"),
                             ("finetune", "mobilenet_ce+thr", "MobileNetV2 fine-tuned, CE + calibrated"),
                             ("finetune", "mobilenet_focal_cw", "MobileNetV2 fine-tuned, focal + CW"),
                             ("finetune", "mobilenet_focal_cw+thr", "MobileNetV2 fine-tuned, focal + CW + calibrated"),
                             ("simple_cnn", "simple_cnn_ce", "Simple CNN (notebook baseline)")]:
        for proto in ["subject", "image"]:
            f = os.path.join(R, sub, f"{proto}_seed0", "model_comparison.csv")
            if os.path.exists(f):
                d = pd.read_csv(f)
                d = d[d.model == name]
                if len(d):
                    r = d.iloc[0]
                    leak.append({"model": label + " (reduced data)", "protocol": proto, "n_splits": 1,
                                 "accuracy": r.accuracy, "balanced_accuracy": r.balanced_accuracy,
                                 "balanced_accuracy_sd": np.nan, "macro_f1": r.macro_f1,
                                 "bal_acc_ci": f"[{r.bal_acc_ci_low:.3f}, {r.bal_acc_ci_high:.3f}]",
                                 "train_seconds": r.train_seconds})
    lk = pd.DataFrame(leak)
    lk.to_csv(os.path.join(a.out, "Model_Comparison.csv"), index=False)
    numbers["model_comparison"] = lk.round(4).replace({np.nan: None}).to_dict("records")
    lines = [r"\begin{tabular}{lccc}", r"\toprule",
             r"Model & Split & Acc. & Bal. acc. \\", r"\midrule"]
    for _, r in lk.iterrows():
        ba = f"{r.balanced_accuracy:.3f}" + (f" $\\pm$ {r.balanced_accuracy_sd:.3f}" if r.n_splits > 1 else "")
        lines.append(f"{r.model} & {r.protocol} & {r.accuracy:.3f} & {ba} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(a.out, "tab_models.tex"), "w").write("\n".join(lines))

    # ---------- binary ----------
    bp = os.path.join(R, "binary", "binary_results_per_seed.csv")
    if os.path.exists(bp):
        b = pd.read_csv(bp)
        bs = b.groupby("protocol")[["slice_auc", "slice_balanced_accuracy", "subject_auc",
                                    "subject_balanced_accuracy"]].agg(["mean", "std"])
        lines = [r"\begin{tabular}{lcccc}", r"\toprule",
                 r"Split & Slice AUC & Slice bal. acc. & Subject AUC & Subject bal. acc. \\", r"\midrule"]
        for proto in ["subject", "image"]:
            r = bs.loc[proto]
            lines.append(f"{proto}-level & " + " & ".join(pm(r[(m, 'mean')], r[(m, 'std')]) for m in
                         ["slice_auc", "slice_balanced_accuracy", "subject_auc", "subject_balanced_accuracy"]) + r" \\")
        lines += [r"\bottomrule", r"\end{tabular}"]
        open(os.path.join(a.out, "tab_binary.tex"), "w").write("\n".join(lines))
        bs.columns = [f"{x}_{y}" for x, y in bs.columns]
        numbers["binary"] = bs.round(4).reset_index().to_dict("records")

    # ---------- workbook ----------
    with pd.ExcelWriter(os.path.join(a.out, "Experimental_Results.xlsx")) as xw:
        ds.to_excel(xw, sheet_name="Dataset")
        ps.to_excel(xw, sheet_name="Frozen_subject_per_split", index=False)
        flat.to_excel(xw, sheet_name="Frozen_subject_summary", index=False)
        if len(pi):
            pi.to_excel(xw, sheet_name="Frozen_image_per_split", index=False)
        lk.to_excel(xw, sheet_name="Model_comparison", index=False)
        st.to_excel(xw, sheet_name="Statistics", index=False)
        if os.path.exists(bp):
            pd.read_csv(bp).to_excel(xw, sheet_name="Binary_per_split", index=False)
    json.dump(numbers, open(os.path.join(a.out, "numbers.json"), "w"), indent=1, default=float)
    print(st.round(4).to_string())
    print(lk.round(3).to_string())


if __name__ == "__main__":
    main()
