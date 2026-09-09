# scripts/17_xgboost_molformer_clintox.py
"""
Train/evaluate an XGBoost classifier (predicting clintox Y / CT_TOX) on the
MolFormer pooler_output embeddings, for the natural-no (Raw) and natural-n
(Standardized) conditions only (not the forced all-Kekulized/all-Aromatic
sets). 5-fold stratified CV, reporting AUROC per fold.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

EMB_DIR = Path(r"c:\Users\uosix\claude\NotationalInconsistency\result\clintox_biased_encode\molformer")
LABELS_PATH = Path(r"c:\Users\uosix\claude\NotationalInconsistency\data\clintox_biased\clintox_natural_no.csv")

CONDITIONS = ["natural-no", "natural-n"]
N_SPLITS = 5
SEED = 0


def run_cv(X, y):
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    aucs = []
    oof_pred = np.zeros(len(y))
    for fold, (train_idx, test_idx) in enumerate(skf.split(X, y)):
        dtrain = xgb.DMatrix(X[train_idx], label=y[train_idx])
        dtest = xgb.DMatrix(X[test_idx], label=y[test_idx])
        pos_weight = (y[train_idx] == 0).sum() / max((y[train_idx] == 1).sum(), 1)
        params = {
            "objective": "binary:logistic",
            "eval_metric": "auc",
            "max_depth": 4,
            "eta": 0.1,
            "scale_pos_weight": pos_weight,
            "seed": SEED,
        }
        booster = xgb.train(params, dtrain, num_boost_round=200)
        pred = booster.predict(dtest)
        oof_pred[test_idx] = pred
        auc = roc_auc_score(y[test_idx], pred)
        aucs.append(auc)
        print(f"  fold {fold}: AUROC={auc:.4f}")
    overall_auc = roc_auc_score(y, oof_pred)
    print(f"  mean fold AUROC={np.mean(aucs):.4f}  |  out-of-fold AUROC={overall_auc:.4f}")
    return aucs, overall_auc


def main():
    labels = pd.read_csv(LABELS_PATH)
    y = labels["Y"].values

    for name in CONDITIONS:
        X = np.load(EMB_DIR / f"{name}.npy")
        assert len(X) == len(y), f"{name}: {len(X)} embeddings != {len(y)} labels"
        print(f"=== {name}: n={len(y)}, positive rate={y.mean():.4f} ===")
        run_cv(X, y)
        print()


if __name__ == "__main__":
    main()
