"""
Stage A: index the OASIS slice dataset and cache frozen MobileNetV2 (ImageNet) embeddings.

Every downstream "frozen backbone" experiment (outline Stage-1: warm-up with frozen base)
reuses these 1280-d global-average-pooled features, which makes repeated subject-level
splits affordable on CPU.

Usage:
  python extract_features.py --data_dir /path/Alzhiehmer_MRI_Data --out features.npz
"""

import argparse
import os
import time

import numpy as np

from oasis_pipeline import index_dataset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--out", default="features.npz")
    ap.add_argument("--img_size", type=int, default=224)
    ap.add_argument("--batch", type=int, default=128)
    args = ap.parse_args()

    import tensorflow as tf
    df = index_dataset(args.data_dir)
    df["scan"] = df["path"].str.extract(r"(OAS1_\d{4}_MR\d_mpr-\d)")[0]
    df["slice"] = df["path"].str.extract(r"_(\d+)\.\w+$")[0].astype(int)
    print(df.groupby("cls").agg(images=("path", "size"), subjects=("subject", "nunique"),
                                scans=("scan", "nunique")))

    base = tf.keras.applications.MobileNetV2(include_top=False, weights="imagenet",
                                             input_shape=(args.img_size, args.img_size, 3),
                                             pooling="avg")

    def load(p):
        img = tf.io.decode_image(tf.io.read_file(p), channels=3, expand_animations=False)
        img = tf.image.resize(tf.cast(img, tf.float32), (args.img_size, args.img_size))
        return tf.keras.applications.mobilenet_v2.preprocess_input(img)

    ds = (tf.data.Dataset.from_tensor_slices(df["path"].to_numpy())
          .map(load, num_parallel_calls=tf.data.AUTOTUNE)
          .batch(args.batch).prefetch(tf.data.AUTOTUNE))
    t0 = time.time()
    feats = []
    for i, x in enumerate(ds):
        feats.append(base(x, training=False).numpy().astype(np.float32))
        if i % 50 == 0:
            done = (i + 1) * args.batch
            print(f"{done}/{len(df)} images, {done / (time.time() - t0):.1f} img/s", flush=True)
    feats = np.concatenate(feats)
    np.savez_compressed(args.out, X=feats, y=df["label"].to_numpy(),
                        subject=df["subject"].to_numpy(), scan=df["scan"].to_numpy(),
                        slice=df["slice"].to_numpy(), path=df["path"].to_numpy())
    df.drop(columns=[]).to_csv(os.path.splitext(args.out)[0] + "_index.csv", index=False)
    print(f"Saved {feats.shape} to {args.out} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
