#!/usr/bin/env python3
import os, json, argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def load_seq(root, relpath):
    p = os.path.join(root, relpath)
    return np.loadtxt(p, dtype=np.float32)  # (T,60) = 20 joints × (x,y,z)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="combined_manifest.csv")
    ap.add_argument("--root", default=".")
    ap.add_argument("--outdir", default="eda_figs")
    ap.add_argument("--samples-per-gesture", type=int, default=2)
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    df = pd.read_csv(args.manifest)

    # --- Sequence length histogram
    plt.figure()
    plt.hist(df["T"], bins=30)
    plt.xlabel("Sequence length (frames)")
    plt.ylabel("Count")
    plt.title("Distribution of sequence lengths")
    plt.tight_layout()
    plt.savefig(os.path.join(args.outdir, "length_hist.png"), dpi=160)
    plt.close()

    # --- Class distribution
    plt.figure(figsize=(12,4))
    df["gesture"].value_counts().plot(kind="bar")
    plt.title("Samples per class")
    plt.tight_layout()
    plt.savefig(os.path.join(args.outdir, "class_counts.png"), dpi=160)
    plt.close()

    # --- Subject distribution
    plt.figure(figsize=(10,4))
    df["subject"].value_counts().plot(kind="bar")
    plt.title("Samples per subject")
    plt.tight_layout()
    plt.savefig(os.path.join(args.outdir, "subject_counts.png"), dpi=160)
    plt.close()

    # --- A few raw time-series: pick a joint and axis to visualize across samples
    # indices: joint j ∈ [0..19], axis a ∈ [0:x,1:y,2:z]
    joint_idx, axis = 10, 2  # example: joint #10, z-axis
    for g, subdf in df.groupby("gesture"):
        sub = subdf.sample(n=min(args.samples_per_gesture, len(subdf)), random_state=0)
        plt.figure()
        for _, r in sub.iterrows():
            arr = load_seq(args.root, r["path"])  # (T,60)
            series = arr[:, 3*joint_idx + axis]
            plt.plot(series)
        plt.title(f"Gesture: {g} — joint {joint_idx}, axis {axis}")
        plt.xlabel("Frame")
        plt.ylabel("Value")
        plt.tight_layout()
        plt.savefig(os.path.join(args.outdir, f"raw_{g}_j{joint_idx}_a{axis}.png"), dpi=160)
        plt.close()

    # --- Feature correlation heatmap (global, rough)
    # Stack all frames; beware memory if huge; sample at most ~50k rows
    sample_paths = df["path"].sample(n=min(len(df), 200), random_state=0).tolist()
    frames = []
    for p in sample_paths:
        a = load_seq(args.root, p)
        if a.shape[0] > 250:
            a = a[::max(1, a.shape[0] // 250)]
        frames.append(a)
    X = np.concatenate(frames, axis=0)  # (N_frames, 60)
    corr = np.corrcoef(X.T)
    plt.figure(figsize=(6,5))
    plt.imshow(corr, interpolation="nearest")
    plt.title("Feature correlation (sampled frames)")
    plt.tight_layout()
    plt.savefig(os.path.join(args.outdir, "feature_corr.png"), dpi=160)
    plt.close()

if __name__ == "__main__":
    main()