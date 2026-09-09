# scripts/18_plot_molformer_xgb_roc.py
"""
Re-run the same 5-fold CV as 17_xgboost_molformer_clintox.py (same seed, so
folds are identical), pick the fold whose AUROC is the median of the 5, and
plot its ROC curve -- for natural-no (Raw) and natural-n (Standardized).
"""
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, roc_curve

EMB_DIR = Path(r"c:\Users\uosix\claude\NotationalInconsistency\result\clintox_biased_encode\molformer")
LABELS_PATH = Path(r"c:\Users\uosix\claude\NotationalInconsistency\data\clintox_biased\clintox_natural_no.csv")
OUT_DIR = Path(r"c:\Users\uosix\claude\NotationalInconsistency\result\clintox_biased_encode")

CONDITIONS = ["natural-no", "natural-n"]
LABELS = {"natural-no": "natural (no / Raw)", "natural-n": "natural (n / Standardized)"}
COLORS = {"natural-no": "tab:red", "natural-n": "darkgreen"}
N_SPLITS = 5
SEED = 0


def median_fold_roc(X, y):
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    folds = []
    for train_idx, test_idx in skf.split(X, y):
        dtrain = xgb.DMatrix(X[train_idx], label=y[train_idx])
        dtest = xgb.DMatrix(X[test_idx], label=y[test_idx])
        pos_weight = (y[train_idx] == 0).sum() / max((y[train_idx] == 1).sum(), 1)
        params = {
            "objective": "binary:logistic", "eval_metric": "auc",
            "max_depth": 4, "eta": 0.1, "scale_pos_weight": pos_weight, "seed": SEED,
        }
        booster = xgb.train(params, dtrain, num_boost_round=200)
        pred = booster.predict(dtest)
        auc = roc_auc_score(y[test_idx], pred)
        folds.append((auc, y[test_idx], pred))

    aucs = [f[0] for f in folds]
    order = np.argsort(aucs)
    median_rank = order[len(order) // 2]  # middle of 5 sorted folds
    auc, y_true, y_pred = folds[median_rank]
    print(f"  fold AUROCs: {[f'{a:.4f}' for a in aucs]}  -> median fold AUROC={auc:.4f}")
    return auc, y_true, y_pred


def main():
    labels = pd.read_csv(LABELS_PATH)
    y = labels["Y"].values

    fig, ax = plt.subplots(figsize=(6, 6))
    for name in CONDITIONS:
        X = np.load(EMB_DIR / f"{name}.npy")
        print(f"=== {name} ===")
        auc, y_true, y_pred = median_fold_roc(X, y)
        fpr, tpr, _ = roc_curve(y_true, y_pred)
        ax.plot(fpr, tpr, color=COLORS[name], label=f"{LABELS[name]} (median fold AUROC={auc:.3f})")

    ax.plot([0, 1], [0, 1], color="gray", linestyle=":", linewidth=1, label="chance")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("clintox CT_TOX: XGBoost on MolFormer embeddings\n(median CV fold)", fontsize=11)
    ax.legend(loc="lower right", fontsize=8)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    fig.tight_layout()

    out_path = OUT_DIR / "260907_clintox_molformer_xgb_ROC_medianfold.png"
    fig.savefig(out_path, dpi=150)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
