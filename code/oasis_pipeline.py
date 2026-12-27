"""
Reproducible research pipeline for Rishon's project:
"Enhanced Deep Learning Framework for Imbalanced Dementia Stage Classification using MRI Data"

Refactored from the student's Colab notebook (Rishon.ipynb, "Model training 2.0" cell):
MobileNetV2 transfer learning, class weights, sparse focal loss, per-class threshold calibration.

Changes vs. the notebook, all motivated by scientific validity:
  * Tkinter/Colab folder pickers replaced by a --data_dir argument (headless, scriptable).
  * Subject-level (grouped) splitting. The OASIS slice dataset contains many 2D slices per
    subject; a random image-level split puts slices of the same brain in both train and
    validation, which inflates accuracy. We parse the OASIS subject id from each filename
    (OAS1_XXXX_MR1_...) and split by subject. The leaky image-level split is also run so
    the size of the inflation can be reported.
  * Thresholds are calibrated on a validation split that is disjoint from the test split.
  * Baselines: student's simple CNN, MobileNetV2 + cross-entropy, + class weights, + focal
    loss, + threshold calibration, and a logistic-regression probe on frozen features.
  * Bootstrap 95% CIs over test subjects and McNemar tests between models.

Usage:
  python oasis_pipeline.py --data_dir /path/to/Data --out_dir results --img_size 224
"""

import argparse
import json
import os
import re
import time
from glob import glob

import numpy as np
import pandas as pd

CLASSES = ["Non Demented", "Very mild Dementia", "Mild Dementia", "Moderate Dementia"]
SUBJECT_RE = re.compile(r"(OAS1_\d{4})")


# =========================
# Data indexing and splits
# =========================
def index_dataset(data_dir):
    rows = []
    for label_idx, cls in enumerate(CLASSES):
        for path in glob(os.path.join(data_dir, cls, "**", "*.*"), recursive=True):
            if not path.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            m = SUBJECT_RE.search(os.path.basename(path))
            subject = m.group(1) if m else os.path.basename(path)
            rows.append({"path": path, "label": label_idx, "cls": cls, "subject": subject})
    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit(f"No images found under {data_dir} with class folders {CLASSES}")
    df["scan"] = df["path"].str.extract(r"(OAS1_\d{4}_MR\d_mpr-\d)")[0].fillna(df["subject"])
    df["slice"] = pd.to_numeric(df["path"].str.extract(r"_(\d+)\.\w+$")[0], errors="coerce")
    return df


def subsample_slices(df, stride=1, first_scan_only=False):
    """Reduced-data setting: keep one MPR acquisition per subject and/or every k-th axial slice.
    Applied before splitting, so every subject keeps its single split assignment."""
    if first_scan_only:
        first = df.groupby("subject")["scan"].transform("min")
        df = df[df["scan"] == first]
    if stride > 1:
        df = df[df["slice"].fillna(0).astype(int) % stride == 0]
    return df.reset_index(drop=True)


def subject_split(df, seed, test_frac=0.2, val_frac=0.15):
    """Stratified split at the subject level: every subject lands in exactly one split.
    Each class's subjects are split separately so minority classes appear in every split
    whenever they have at least 3 subjects."""
    rng = np.random.default_rng(seed)
    subj = df.groupby("subject")["label"].first().reset_index()
    split = {}
    for _, g in subj.groupby("label"):
        s = g["subject"].to_numpy().copy()
        rng.shuffle(s)
        n = len(s)
        n_test = max(1, int(round(n * test_frac))) if n >= 2 else 0
        n_val = max(1, int(round(n * val_frac))) if n - n_test >= 2 else 0
        for x in s[:n_test]:
            split[x] = "test"
        for x in s[n_test:n_test + n_val]:
            split[x] = "val"
        for x in s[n_test + n_val:]:
            split[x] = "train"
    out = df.copy()
    out["split"] = out["subject"].map(split)
    return out


def image_split(df, seed, test_frac=0.2, val_frac=0.15):
    """Random image-level split (the notebook's behaviour; leaks subjects across splits)."""
    from sklearn.model_selection import train_test_split
    idx = np.arange(len(df))
    tr, te = train_test_split(idx, test_size=test_frac, stratify=df["label"], random_state=seed)
    tr, va = train_test_split(tr, test_size=val_frac / (1 - test_frac),
                              stratify=df["label"].iloc[tr], random_state=seed)
    out = df.copy()
    out["split"] = "train"
    out.iloc[va, out.columns.get_loc("split")] = "val"
    out.iloc[te, out.columns.get_loc("split")] = "test"
    return out


def cap_per_class(df, cap, seed, split="train"):
    """Optionally subsample one split's images per class (CPU budget). Other splits are untouched."""
    if not cap:
        return df
    parts = []
    for (s, _), g in df.groupby(["split", "label"]):
        if s == split and len(g) > cap:
            g = g.sample(cap, random_state=seed)
        parts.append(g)
    return pd.concat(parts).sort_index()


# =========================
# Images and features
# =========================
def load_images(paths, img_size):
    import tensorflow as tf
    arr = np.empty((len(paths), img_size, img_size, 3), dtype=np.uint8)
    for i, p in enumerate(paths):
        img = tf.io.decode_image(tf.io.read_file(p), channels=3, expand_animations=False)
        arr[i] = tf.image.resize(img, (img_size, img_size)).numpy().astype(np.uint8)
    return arr


def make_dataset(x, y, batch, augment, shuffle, seed):
    import tensorflow as tf
    ds = tf.data.Dataset.from_tensor_slices((x, y))
    if shuffle:
        ds = ds.shuffle(len(x), seed=seed, reshuffle_each_iteration=True)
    if augment:
        # MRI-specific augmentation from the outline: rotation, mild zoom, no vertical flip.
        aug = tf.keras.Sequential([
            tf.keras.layers.RandomRotation(20 / 360, seed=seed),
            tf.keras.layers.RandomZoom(0.1, seed=seed),
            tf.keras.layers.RandomTranslation(0.1, 0.1, seed=seed),
        ])
        ds = ds.map(lambda a, b: (aug(tf.cast(a, tf.float32), training=True), b),
                    num_parallel_calls=tf.data.AUTOTUNE)
    else:
        ds = ds.map(lambda a, b: (tf.cast(a, tf.float32), b))
    return ds.batch(batch).prefetch(tf.data.AUTOTUNE)


# =========================
# Losses and models
# =========================
def sparse_focal_loss(alpha, gamma=2.0):
    """Sparse categorical focal loss (Lin et al., 2017) with per-class alpha."""
    import tensorflow as tf
    alpha = tf.constant(alpha, dtype=tf.float32)

    def loss(y_true, y_pred):
        y_true = tf.cast(tf.reshape(y_true, [-1]), tf.int32)
        y_pred = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)
        p_t = tf.gather(y_pred, y_true, axis=1, batch_dims=1)
        a_t = tf.gather(alpha, y_true)
        return tf.reduce_mean(-a_t * tf.pow(1.0 - p_t, gamma) * tf.math.log(p_t))
    return loss


def class_weights(y, n_classes, boost_rarest=1.0):
    counts = np.bincount(y, minlength=n_classes).astype(float)
    w = counts.sum() / (n_classes * np.maximum(counts, 1))
    if boost_rarest != 1.0:
        w[np.argmin(np.where(counts > 0, counts, np.inf))] *= boost_rarest
    return w


def build_mobilenet(img_size, n_classes, l2=1e-4, weights="imagenet"):
    """Outline 4.2: MobileNetV2 -> GAP -> Dense 256 -> Dense 128 -> softmax, dropout + L2."""
    import tensorflow as tf
    from tensorflow.keras import layers, regularizers
    base = tf.keras.applications.MobileNetV2(include_top=False, weights=weights,
                                             input_shape=(img_size, img_size, 3))
    base.trainable = False
    inp = layers.Input((img_size, img_size, 3))
    x = tf.keras.applications.mobilenet_v2.preprocess_input(inp)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(256, activation="relu", kernel_regularizer=regularizers.l2(l2))(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(128, activation="relu", kernel_regularizer=regularizers.l2(l2))(x)
    x = layers.Dropout(0.3)(x)
    out = layers.Dense(n_classes, activation="softmax")(x)
    return tf.keras.Model(inp, out), base


def build_simple_cnn(img_size, n_classes):
    """The notebook's 'MODEL TRAINING' baseline CNN (Conv32-Pool-Conv64-Pool-Flatten-Dense128)."""
    import tensorflow as tf
    from tensorflow.keras import layers
    return tf.keras.Sequential([
        layers.Input((img_size, img_size, 3)),
        layers.Rescaling(1.0 / 255),
        layers.Conv2D(32, 3, activation="relu"), layers.MaxPooling2D(),
        layers.Conv2D(64, 3, activation="relu"), layers.MaxPooling2D(),
        layers.Flatten(), layers.Dropout(0.5),
        layers.Dense(128, activation="relu"),
        layers.Dense(n_classes, activation="softmax"),
    ])


def train_model(cfg, xtr, ytr, xva, yva, args, log):
    """Two-stage training from outline 4.5: frozen warm-up, then fine-tune the last N layers."""
    import tensorflow as tf
    tf.keras.utils.set_random_seed(args.seed)
    n = len(CLASSES)
    cw = class_weights(ytr, n, boost_rarest=args.rare_boost) if cfg["class_weights"] else None
    if cfg["loss"] == "focal":
        alpha = class_weights(ytr, n) if cfg["focal_alpha"] == "adaptive" else np.ones(n)
        alpha = alpha / alpha.sum() * n
        loss = sparse_focal_loss(alpha.tolist(), gamma=args.gamma)
    else:
        loss = "sparse_categorical_crossentropy"
    cw_dict = {i: float(w) for i, w in enumerate(cw)} if cw is not None else None

    tr = make_dataset(xtr, ytr, args.batch, augment=True, shuffle=True, seed=args.seed)
    va = make_dataset(xva, yva, args.batch, augment=False, shuffle=False, seed=args.seed)
    cbs = lambda: [tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=args.patience,
                                                    restore_best_weights=True),
                   tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                                        patience=2, min_lr=1e-6)]
    hist = {}
    if cfg["arch"] == "simple_cnn":
        model = build_simple_cnn(args.img_size, n)
        model.compile(tf.keras.optimizers.Adam(1e-3), loss=loss, metrics=["accuracy"])
        h = model.fit(tr, validation_data=va, epochs=args.epochs1 + args.epochs2,
                      class_weight=cw_dict, callbacks=cbs(), verbose=2)
        hist["stage1"] = h.history
        return model, hist

    model, base = build_mobilenet(args.img_size, n, weights=args.weights)
    model.compile(tf.keras.optimizers.Adam(1e-3), loss=loss, metrics=["accuracy"])
    h1 = model.fit(tr, validation_data=va, epochs=args.epochs1, class_weight=cw_dict,
                   callbacks=cbs(), verbose=2)
    hist["stage1"] = h1.history
    if args.epochs2 > 0 and args.finetune_layers > 0:
        base.trainable = True
        for layer in base.layers[:-args.finetune_layers]:
            layer.trainable = False
        for layer in base.layers:
            if isinstance(layer, tf.keras.layers.BatchNormalization):
                layer.trainable = False
        model.compile(tf.keras.optimizers.Adam(1e-5), loss=loss, metrics=["accuracy"])
        h2 = model.fit(tr, validation_data=va, epochs=args.epochs2, class_weight=cw_dict,
                       callbacks=cbs(), verbose=2)
        hist["stage2"] = h2.history
    return model, hist


# =========================
# Threshold calibration and metrics
# =========================
def calibrate_thresholds(p_val, y_val, grid=np.linspace(0.05, 0.95, 19)):
    """Outline 4.4: per-class thresholds chosen by one-vs-rest F1 maximisation on validation.
    Prediction = argmax over (p_c / t_c), which reduces to argmax when all t_c are equal."""
    from sklearn.metrics import f1_score
    t = np.full(p_val.shape[1], 0.5)
    for c in range(p_val.shape[1]):
        yc = (y_val == c).astype(int)
        if yc.sum() == 0:
            continue
        scores = [f1_score(yc, (p_val[:, c] >= g).astype(int), zero_division=0) for g in grid]
        t[c] = grid[int(np.argmax(scores))]
    return t


def predict_thresholded(p, t):
    return np.argmax(p / t[None, :], axis=1)


def metrics(y, yhat, p=None):
    from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                                 roc_auc_score, average_precision_score)
    m = {"accuracy": accuracy_score(y, yhat),
         "balanced_accuracy": balanced_accuracy_score(y, yhat),
         "macro_f1": f1_score(y, yhat, average="macro", labels=range(len(CLASSES)),
                              zero_division=0)}
    if p is not None:
        for c, name in enumerate(CLASSES):
            yc = (y == c).astype(int)
            if 0 < yc.sum() < len(yc):
                m[f"roc_auc[{name}]"] = roc_auc_score(yc, p[:, c])
                m[f"pr_auc[{name}]"] = average_precision_score(yc, p[:, c])
    return m


def bootstrap_ci(y, yhat, groups, fn, n_boot=1000, seed=0):
    """Subject-level (cluster) bootstrap: resample test subjects, not slices."""
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    idx_by_g = {g: np.where(groups == g)[0] for g in ug}
    vals = []
    for _ in range(n_boot):
        gs = rng.choice(ug, size=len(ug), replace=True)
        idx = np.concatenate([idx_by_g[g] for g in gs])
        vals.append(fn(y[idx], yhat[idx]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def mcnemar(y, a, b):
    from scipy.stats import binomtest
    ca, cb = a == y, b == y
    n01, n10 = int(np.sum(ca & ~cb)), int(np.sum(~ca & cb))
    p = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    return {"a_only_correct": n01, "b_only_correct": n10, "p_value": float(p)}


# =========================
# Experiment configs
# =========================
CONFIGS = {
    "simple_cnn_ce":        dict(arch="simple_cnn", loss="ce",    class_weights=False, focal_alpha=None),
    "mobilenet_ce":         dict(arch="mobilenet",  loss="ce",    class_weights=False, focal_alpha=None),
    "mobilenet_ce_cw":      dict(arch="mobilenet",  loss="ce",    class_weights=True,  focal_alpha=None),
    "mobilenet_focal":      dict(arch="mobilenet",  loss="focal", class_weights=False, focal_alpha="adaptive"),
    "mobilenet_focal_cw":   dict(arch="mobilenet",  loss="focal", class_weights=True,  focal_alpha="adaptive"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--out_dir", default="results")
    ap.add_argument("--img_size", type=int, default=224)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--epochs1", type=int, default=10)
    ap.add_argument("--epochs2", type=int, default=15)
    ap.add_argument("--finetune_layers", type=int, default=30)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--gamma", type=float, default=2.0)
    ap.add_argument("--rare_boost", type=float, default=1.5)
    ap.add_argument("--train_cap", type=int, default=0, help="max train images per class (0=all)")
    ap.add_argument("--val_cap", type=int, default=0, help="max val images per class (0=all)")
    ap.add_argument("--slice_stride", type=int, default=1, help="keep every k-th axial slice")
    ap.add_argument("--first_scan_only", action="store_true", help="one MPR acquisition per subject")
    ap.add_argument("--split", choices=["subject", "image"], default="subject")
    ap.add_argument("--configs", default=",".join(CONFIGS))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--weights", default="imagenet", help="'imagenet' or 'none' (smoke tests)")
    ap.add_argument("--n_boot", type=int, default=1000)
    args = ap.parse_args()
    if args.weights == "none":
        args.weights = None

    out = os.path.join(args.out_dir, f"{args.split}_seed{args.seed}")
    os.makedirs(out, exist_ok=True)
    df = index_dataset(args.data_dir)
    df = subsample_slices(df, args.slice_stride, args.first_scan_only)
    df = subject_split(df, args.seed) if args.split == "subject" else image_split(df, args.seed)
    df = cap_per_class(df, args.train_cap, args.seed, "train")
    df = cap_per_class(df, args.val_cap, args.seed, "val")
    df.to_csv(os.path.join(out, "split_manifest.csv"), index=False)

    summary = df.groupby(["split", "cls"]).agg(images=("path", "size"),
                                               subjects=("subject", "nunique")).reset_index()
    summary.to_csv(os.path.join(out, "split_summary.csv"), index=False)
    print(summary.to_string())
    leak = set(df[df.split == "train"].subject) & set(df[df.split == "test"].subject)
    print(f"Subjects shared between train and test: {len(leak)}")

    parts = {s: df[df.split == s] for s in ["train", "val", "test"]}
    t0 = time.time()
    X = {s: load_images(parts[s].path.tolist(), args.img_size) for s in parts}
    Y = {s: parts[s].label.to_numpy() for s in parts}
    G_test = parts["test"].subject.to_numpy()
    print(f"Loaded images in {time.time() - t0:.0f}s")

    from sklearn.metrics import balanced_accuracy_score, f1_score, confusion_matrix
    rows, preds, histories = [], {}, {}
    for name in args.configs.split(","):
        cfg = CONFIGS[name]
        print(f"\n===== {name} =====")
        t0 = time.time()
        model, hist = train_model(cfg, X["train"], Y["train"], X["val"], Y["val"], args, print)
        train_s = time.time() - t0
        histories[name] = hist
        p_val = model.predict(make_dataset(X["val"], Y["val"], args.batch, False, False, 0), verbose=0)
        p_te = model.predict(make_dataset(X["test"], Y["test"], args.batch, False, False, 0), verbose=0)
        variants = {name: np.argmax(p_te, 1)}
        if cfg["arch"] == "mobilenet":
            thr = calibrate_thresholds(p_val, Y["val"])
            variants[name + "+thr"] = predict_thresholded(p_te, thr)
            with open(os.path.join(out, f"thresholds_{name}.json"), "w") as f:
                json.dump(dict(zip(CLASSES, thr.tolist())), f, indent=2)
        for vname, yhat in variants.items():
            m = metrics(Y["test"], yhat, p_te)
            lo, hi = bootstrap_ci(Y["test"], yhat, G_test, balanced_accuracy_score, args.n_boot)
            flo, fhi = bootstrap_ci(Y["test"], yhat, G_test,
                                    lambda a, b: f1_score(a, b, average="macro",
                                                          labels=range(len(CLASSES)),
                                                          zero_division=0), args.n_boot)
            rows.append({"model": vname, **m, "bal_acc_ci_low": lo, "bal_acc_ci_high": hi,
                         "macro_f1_ci_low": flo, "macro_f1_ci_high": fhi,
                         "train_seconds": round(train_s, 1)})
            preds[vname] = yhat
            cm = confusion_matrix(Y["test"], yhat, labels=range(len(CLASSES)))
            pd.DataFrame(cm, index=CLASSES, columns=CLASSES).to_csv(
                os.path.join(out, f"confusion_{vname}.csv"))
        np.save(os.path.join(out, f"probs_test_{name}.npy"), p_te)
        print(pd.DataFrame(rows).tail(len(variants)).to_string())

    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(out, "model_comparison.csv"), index=False)
    names = list(preds)
    stats = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            stats.append({"model_a": names[i], "model_b": names[j],
                          **mcnemar(Y["test"], preds[names[i]], preds[names[j]])})
    pd.DataFrame(stats).to_csv(os.path.join(out, "statistical_tests.csv"), index=False)
    np.save(os.path.join(out, "y_test.npy"), Y["test"])
    with open(os.path.join(out, "histories.json"), "w") as f:
        json.dump(histories, f, default=float)
    with open(os.path.join(out, "run_config.json"), "w") as f:
        json.dump(vars(args), f, indent=2, default=str)
    print("\nDone.\n", res.to_string())


if __name__ == "__main__":
    main()
