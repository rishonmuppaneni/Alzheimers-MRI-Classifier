"""
Generate every manuscript figure directly from saved experiment outputs in results/.
No numbers are typed in by hand: each figure reads the CSV / NPZ / JSON written by the
experiment scripts.

Usage: python make_figures.py --results ../results --out ../figures
"""

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch

from oasis_pipeline import CLASSES

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
SHORT = ["ND", "VMD", "MD", "MoD"]
HEAD_LABEL = {"logreg": "LogReg", "logreg_balanced": "LogReg (bal.)", "mlp_ce": "MLP CE",
              "mlp_ce_cw": "MLP CE+CW", "mlp_focal": "MLP Focal", "mlp_focal_cw": "MLP Focal+CW"}

plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.axisbelow": True, "savefig.dpi": 300, "savefig.bbox": "tight"})


def methodology(out):
    fig, ax = plt.subplots(figsize=(7.0, 1.9))
    ax.axis("off")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 30)
    steps = [("OASIS-1\nslices\n86,437 JPG\n347 subj.", SERIES[0]),
             ("Subject-\nlevel split\ntrain/val/\ntest", SERIES[2]),
             ("Resize\n224x224\nMRI aug.", SERIES[0]),
             ("MobileNetV2\n(ImageNet)\nGAP-256-\n128-softmax", SERIES[6]),
             ("Class\nweights +\nfocal loss\n(gamma=2)", SERIES[1]),
             ("Per-class\nthreshold\ncalibration\n(val F1)", SERIES[1]),
             ("Bal. acc.,\nmacro-F1,\nAUC, subj.\nbootstrap", SERIES[2])]
    w, gap = 12.4, 1.9
    for i, (txt, col) in enumerate(steps):
        x = 0.5 + i * (w + gap)
        ax.add_patch(FancyBboxPatch((x, 6), w, 18, boxstyle="round,pad=0.3,rounding_size=1.2",
                                    fc="white", ec=col, lw=1.4))
        ax.text(x + w / 2, 15, txt, ha="center", va="center", fontsize=6.0, color=INK, linespacing=1.15)
        if i < len(steps) - 1:
            ax.annotate("", xy=(x + w + gap - 0.1, 15), xytext=(x + w + 0.3, 15),
                        arrowprops=dict(arrowstyle="-|>", color=INK2, lw=0.9))
    ax.text(50, 1.5, "Two-stage training: Stage 1 frozen backbone (warm-up), "
            "Stage 2 fine-tune last 30 layers (LR 1e-5)", ha="center", fontsize=6.6, color=INK2)
    fig.savefig(os.path.join(out, "Methodology.png"))
    plt.close(fig)


def model_comparison(res, out):
    """Balanced accuracy (mean ± sd over subject-level splits) per head, argmax vs thresholded."""
    s = res[res.protocol == "subject"]
    g = s.groupby(["head", "decode"])["balanced_accuracy"].agg(["mean", "std"]).reset_index()
    heads = [h for h in HEAD_LABEL if h in set(g["head"])]
    x = np.arange(len(heads))
    fig, ax = plt.subplots(figsize=(3.5, 2.3))
    for j, (dec, col) in enumerate([("argmax", SERIES[0]), ("thresholded", SERIES[1])]):
        d = g[g.decode == dec].set_index("head").loc[heads]
        ax.bar(x + (j - 0.5) * 0.36, d["mean"], 0.34, yerr=d["std"], color=col,
               error_kw=dict(lw=0.8, capsize=2, ecolor=INK2),
               label="Argmax" if dec == "argmax" else "Calibrated thresholds")
    ax.axhline(0.25, color=INK2, lw=0.8, ls="--")
    ax.text(-0.45, 0.235, "chance (0.25)", color=INK2, fontsize=6, ha="left", va="top")
    ax.set_xticks(x, [HEAD_LABEL[h] for h in heads], rotation=30, ha="right")
    ax.set_ylabel("Balanced accuracy (subject split)")
    ax.set_ylim(0, max(0.8, float(g["mean"].max() + g["std"].max() + 0.05)))
    ax.legend(frameon=False, fontsize=6.5, loc="upper left")
    fig.savefig(os.path.join(out, "Model_Comparison.png"))
    plt.close(fig)


def leakage(res_s, res_i, extra, out):
    """Same models, subject-level vs image-level split."""
    rows = []
    for head in ["logreg_balanced", "mlp_ce", "mlp_focal_cw"]:
        for proto, r in [("subject", res_s), ("image", res_i)]:
            d = r[(r["head"] == head) & (r.decode == "argmax")]["balanced_accuracy"]
            if len(d):
                rows.append((HEAD_LABEL[head] + " (frozen)", proto, d.mean(), d.std() if len(d) > 1 else 0))
    rows += extra
    df = pd.DataFrame(rows, columns=["model", "protocol", "mean", "std"])
    models = list(dict.fromkeys(df.model))
    y = np.arange(len(models))
    fig, ax = plt.subplots(figsize=(3.5, 0.45 * len(models) + 0.8))
    for j, (proto, col, lab) in enumerate([("image", SERIES[7], "Image-level split (leaky)"),
                                           ("subject", SERIES[0], "Subject-level split")]):
        d = df[df.protocol == proto].set_index("model").reindex(models)
        ax.barh(y + (j - 0.5) * 0.36, d["mean"], 0.34, xerr=d["std"].fillna(0), color=col,
                label=lab, error_kw=dict(lw=0.8, capsize=2, ecolor=INK2))
        for yi, v in zip(y, d["mean"]):
            if not np.isnan(v):
                ax.text(v + 0.01, yi + (j - 0.5) * 0.36, f"{v:.2f}", va="center", fontsize=6, color=INK)
    ax.set_yticks(y, models)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.12)
    ax.set_xlabel("Balanced accuracy (test)")
    ax.legend(frameon=False, fontsize=6.5, loc="lower center", bbox_to_anchor=(0.4, 1.0), ncol=2)
    fig.savefig(os.path.join(out, "Leakage_Subject_vs_Image_Split.png"))
    plt.close(fig)


def confusion(cm, title, path):
    cm = np.asarray(cm, dtype=float)
    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(2.4, 2.2))
    ax.grid(False)
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{int(cm[i, j])}\n{norm[i, j]:.2f}", ha="center", va="center",
                    fontsize=5.8, color="white" if norm[i, j] > 0.6 else INK)
    ax.set_xticks(range(4), SHORT)
    ax.set_yticks(range(4), SHORT)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title, fontsize=7)
    fig.savefig(path)
    plt.close(fig)


def roc_pr(npz, path):
    from sklearn.metrics import roc_curve, precision_recall_curve, roc_auc_score, average_precision_score
    d = np.load(npz, allow_pickle=True)
    p, y = d["p"], d["y"]
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.4))
    for c in range(4):
        yc = (y == c).astype(int)
        if yc.sum() == 0:
            continue
        f, t, _ = roc_curve(yc, p[:, c])
        axs[0].plot(f, t, color=SERIES[c], lw=1.5, label=f"{SHORT[c]} (AUC {roc_auc_score(yc, p[:, c]):.2f})")
        pr, rc, _ = precision_recall_curve(yc, p[:, c])
        axs[1].plot(rc, pr, color=SERIES[c], lw=1.5,
                    label=f"{SHORT[c]} (AP {average_precision_score(yc, p[:, c]):.2f}, prev. {yc.mean():.3f})")
    axs[0].plot([0, 1], [0, 1], color=INK2, lw=0.7, ls="--")
    axs[0].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC (one-vs-rest)")
    axs[1].set(xlabel="Recall", ylabel="Precision", title="Precision-recall (one-vs-rest)")
    for a in axs:
        a.legend(frameon=False, fontsize=6)
        a.title.set_fontsize(7.5)
    fig.savefig(path)
    plt.close(fig)


def training_curves(hist_path, name, path):
    h = json.load(open(hist_path))[name]
    acc = h["stage1"]["accuracy"] + h.get("stage2", {}).get("accuracy", [])
    vacc = h["stage1"]["val_accuracy"] + h.get("stage2", {}).get("val_accuracy", [])
    loss = h["stage1"]["loss"] + h.get("stage2", {}).get("loss", [])
    vloss = h["stage1"]["val_loss"] + h.get("stage2", {}).get("val_loss", [])
    n1 = len(h["stage1"]["accuracy"])
    e = np.arange(1, len(acc) + 1)
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.2))
    for a, (tr, va, lab) in zip(axs, [(acc, vacc, "Accuracy"), (loss, vloss, "Loss")]):
        a.plot(e, tr, color=SERIES[0], lw=1.5, marker="o", ms=3, label="Train")
        a.plot(e, va, color=SERIES[1], lw=1.5, marker="o", ms=3, label="Validation")
        if "stage2" in h:
            a.axvline(n1 + 0.5, color=INK2, lw=0.8, ls=":")
            a.text(n1 + 0.6, a.get_ylim()[1], " Stage 2", va="top", fontsize=6, color=INK2)
        a.set(xlabel="Epoch", ylabel=lab)
        a.legend(frameon=False, fontsize=6.5)
    fig.savefig(path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="../results")
    ap.add_argument("--out", default="../figures")
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, "Additional_Figures"), exist_ok=True)
    add = os.path.join(a.out, "Additional_Figures")
    methodology(a.out)

    rs = pd.read_csv(os.path.join(a.results, "frozen_subject", "frozen_results_per_seed.csv"))
    ri_path = os.path.join(a.results, "frozen_image", "frozen_results_per_seed.csv")
    ri = pd.read_csv(ri_path) if os.path.exists(ri_path) else rs.iloc[0:0]
    model_comparison(rs, a.out)

    extra = []
    for sub, name, label in [("finetune", "mobilenet_focal_cw", "MobileNetV2 fine-tuned Focal+CW"),
                             ("simple_cnn", "simple_cnn_ce", "Simple CNN (student baseline)")]:
        for proto in ["subject", "image"]:
            f = os.path.join(a.results, sub, f"{proto}_seed0", "model_comparison.csv")
            if os.path.exists(f):
                d = pd.read_csv(f)
                d = d[d.model == name]
                if len(d):
                    extra.append((label, proto, float(d.balanced_accuracy.iloc[0]), 0.0))
    leakage(rs, ri, extra, a.out)

    cms = json.load(open(os.path.join(a.results, "frozen_subject", "confusion_matrices.json")))
    for key in ["subject|0|mlp_focal_cw|argmax", "subject|0|mlp_focal_cw|thresholded",
                "subject|0|mlp_ce|argmax"]:
        if key in cms:
            _, s, head, dec = key.split("|")
            confusion(cms[key]["cm"], f"{HEAD_LABEL[head]}, {dec} (split {s})",
                      os.path.join(add, f"Confusion_{head}_{dec}_s{s}.png"))
    npz = os.path.join(a.results, "frozen_subject", "probs_subject_s0_mlp_focal_cw.npz")
    if os.path.exists(npz):
        roc_pr(npz, os.path.join(add, "ROC_PR_mlp_focal_cw_s0.png"))
    for sub, name in [("finetune", "mobilenet_focal_cw"), ("finetune", "mobilenet_ce")]:
        hp = os.path.join(a.results, sub, "subject_seed0", "histories.json")
        if os.path.exists(hp) and name in json.load(open(hp)):
            training_curves(hp, name, os.path.join(add, f"Training_Curves_{name}.png"))
        cm = os.path.join(a.results, sub, "subject_seed0", f"confusion_{name}+thr.csv")
        if os.path.exists(cm):
            confusion(pd.read_csv(cm, index_col=0).to_numpy(), f"Fine-tuned {name}+thr",
                      os.path.join(add, f"Confusion_finetuned_{name}_thr.png"))
    print("figures written to", a.out)


if __name__ == "__main__":
    main()
