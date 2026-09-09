# scripts/14_plot_molformer_tsne.py
"""
t-SNE of MolFormer pooler_output embeddings across the same 4 clintox
notation conditions used for the Transformer-VAE mu comparison.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE

EMB_DIR = Path(r"c:\Users\uosix\claude\NotationalInconsistency\result\clintox_biased_encode\molformer")
OUT_DIR = Path(r"c:\Users\uosix\claude\NotationalInconsistency\result\clintox_biased_encode")
NATURAL_NO_LABELS = Path(r"c:\Users\uosix\claude\NotationalInconsistency\data\clintox_biased\clintox_natural_no.csv")

# draw order matters when clusters overlap: later = on top
NAMES = ["natural-no", "natural-n", "all-Kekulized", "all-Aromatic"]
COLORS = {
    "all-Kekulized": "tab:blue",
    "all-Aromatic": "magenta",  # complementary to natural-n's green, so overlap is visible
    "natural-n": "darkgreen",
    "natural-no": "tab:red",
}
MARKERS = {
    "all-Kekulized": "o",
    "all-Aromatic": "o",
    "natural-n": "o",
    "natural-no": "o",
}
LABELS = {
    "all-Kekulized": "all-Kekulized",
    "all-Aromatic": "all-Aromatic",
    "natural-n": "natural (n / Standardized)",
    "natural-no": "natural (no / Raw)",
}


def main():
    embs = []
    labels = []
    for name in NAMES:
        emb = np.load(EMB_DIR / f"{name}.npy")
        embs.append(emb)
        labels += [name] * len(emb)
        print(f"{name}: {emb.shape}")

    X = np.concatenate(embs, axis=0)
    labels = np.array(labels)

    print(f"running t-SNE on {X.shape[0]} points x {X.shape[1]} dims ...")
    tsne_emb = TSNE(n_components=2, random_state=72, init="pca", perplexity=30).fit_transform(X)

    no_y = pd.read_csv(NATURAL_NO_LABELS)["Y"].values

    fig, ax = plt.subplots(figsize=(7, 7))
    for name in NAMES:
        mask = labels == name
        if name == "natural-no":
            # positives (Y=1) get a black outline so they stand out within the Raw cluster
            pos = no_y == 1
            idx = np.where(mask)[0]
            neg_idx, pos_idx = idx[~pos], idx[pos]
            ax.scatter(tsne_emb[neg_idx, 0], tsne_emb[neg_idx, 1],
                       s=8, alpha=0.35, linewidths=0,
                       label=f"{LABELS[name]} (n={len(neg_idx)})",
                       color=COLORS[name], marker=MARKERS[name])
            ax.scatter(tsne_emb[pos_idx, 0], tsne_emb[pos_idx, 1],
                       s=18, alpha=0.9, linewidths=0.8, edgecolors="black",
                       label=f"{LABELS[name]}, Y=1 (n={len(pos_idx)})",
                       color=COLORS[name], marker=MARKERS[name])
        else:
            ax.scatter(tsne_emb[mask, 0], tsne_emb[mask, 1],
                       s=8,
                       alpha=0.35,
                       linewidths=0,
                       label=f"{LABELS[name]} (n={mask.sum()})",
                       color=COLORS[name], marker=MARKERS[name])
    ax.set_title("clintox MolFormer embedding: t-SNE across notation conditions")
    ax.legend(loc="best", fontsize=8, markerscale=2)
    ax.set_xticks([])
    ax.set_yticks([])
    fig.tight_layout()

    out_path = OUT_DIR / "260820_clintox_molformer_tsne_4cond.png"
    fig.savefig(out_path, dpi=150)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
