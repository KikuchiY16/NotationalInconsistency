# scripts/16_plot_chemberta_mol2vec_tsne.py
"""
t-SNE of ChemBERTa / Mol2Vec embeddings across the same 4 clintox notation
conditions, styled the same as 14_plot_molformer_tsne.py (unified marker
size/shape, natural-no positives outlined in black).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE

RESULT_DIR = Path(r"c:\Users\uosix\claude\NotationalInconsistency\result\clintox_biased_encode")
NATURAL_NO_LABELS = Path(r"c:\Users\uosix\claude\NotationalInconsistency\data\clintox_biased\clintox_natural_no.csv")

NAMES = ["natural-no", "natural-n", "all-Kekulized", "all-Aromatic"]
COLORS = {
    "all-Kekulized": "tab:blue",
    "all-Aromatic": "magenta",
    "natural-n": "darkgreen",
    "natural-no": "tab:red",
}
LABELS = {
    "all-Kekulized": "all-Kekulized",
    "all-Aromatic": "all-Aromatic",
    "natural-n": "natural (n / Standardized)",
    "natural-no": "natural (no / Raw)",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=["chemberta", "mol2vec"])
    args = ap.parse_args()

    emb_dir = RESULT_DIR / args.method
    embs, labels = [], []
    for name in NAMES:
        emb = np.load(emb_dir / f"{name}.npy")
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
            pos = no_y == 1
            idx = np.where(mask)[0]
            neg_idx, pos_idx = idx[~pos], idx[pos]
            ax.scatter(tsne_emb[neg_idx, 0], tsne_emb[neg_idx, 1],
                       s=8, alpha=0.35, linewidths=0,
                       label=f"{LABELS[name]} (n={len(neg_idx)})",
                       color=COLORS[name])
            ax.scatter(tsne_emb[pos_idx, 0], tsne_emb[pos_idx, 1],
                       s=18, alpha=0.9, linewidths=0.8, edgecolors="black",
                       label=f"{LABELS[name]}, Y=1 (n={len(pos_idx)})",
                       color=COLORS[name])
        else:
            ax.scatter(tsne_emb[mask, 0], tsne_emb[mask, 1],
                       s=8, alpha=0.35, linewidths=0,
                       label=f"{LABELS[name]} (n={mask.sum()})",
                       color=COLORS[name])
    method_title = {"chemberta": "ChemBERTa", "mol2vec": "Mol2Vec"}[args.method]
    ax.set_title(f"clintox {method_title} embedding: t-SNE across notation conditions")
    ax.legend(loc="best", fontsize=8, markerscale=2)
    ax.set_xticks([])
    ax.set_yticks([])
    fig.tight_layout()

    out_path = RESULT_DIR / f"260821_clintox_{args.method}_tsne_4cond.png"
    fig.savefig(out_path, dpi=150)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
