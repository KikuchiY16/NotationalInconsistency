# scripts/4_aggregate_results.py
"""
Reproduce data/summary_with_params.csv and data/downstream.csv from the
per-run outputs under result/.

summary_with_params.csv
    For every result/250509_AllPubchem_Mol_n_<run>_<cond>_<dataset> folder,
    take the "Partial accuracy (greedy decode)" value from the first (only)
    row of that folder's val_score.csv, and split the folder name into
    Param_1..Param_7 by "_" (dropping the leading date token "250509").

downstream.csv
    For the 6 classification datasets (bace, BBBP, clintox, sider, tox21,
    toxcast_data) x 3 runs x {Raw, Standardized}, recompute the AUROC from
    the classifier's predicted scores ({dataset}_pred.csv) and true labels
    ({dataset}_prep6.csv, 2nd column) with sklearn.metrics.roc_auc_score,
    rounded to 3 decimals. This reproduces the number matplotlib prints in
    the "ROC curve (area = ...)" legend of result/.../{dataset}.png.
    Note: it is the plain "{dataset}.png" (ROC curve), not "{dataset}_AUPRC.png"
    (precision-recall curve, a different metric) that matches these values.

    Cross-checking this script's output against data/downstream.csv found one
    discrepancy: clintox/no2 (250509_AllPubchem_Mol_n_2_no_clintox) was recorded
    as 0.97, but both the recomputed AUROC and that folder's clintox.png legend
    read 0.947. This looks like a transcription slip from when downstream.csv
    was first assembled; data/downstream.csv has been corrected to 0.947.
"""
import argparse
from pathlib import Path

import pandas as pd
from sklearn.metrics import roc_auc_score

DOWNSTREAM_DATASETS = ["bace", "BBBP", "clintox", "sider", "tox21", "toxcast_data"]
DOWNSTREAM_DISPLAY_NAMES = {"toxcast_data": "toxcast"}
RUNS = [1, 2, 3]
CONDITIONS = ["no", "n"]  # no = Raw, n = Standardized


def build_summary_with_params(result_dir: Path) -> pd.DataFrame:
    rows = []
    for folder in sorted(result_dir.glob("250509_*")):
        val_score_path = folder / "val_score.csv"
        if not val_score_path.exists():
            continue
        val_score = pd.read_csv(val_score_path)
        partial_accuracy = val_score.loc[0, "Partial accuracy (greedy decode)"]

        params = folder.name.split("_")[1:]  # drop leading "250509"
        row = {"Filename": folder.name, "Partial accuracy": partial_accuracy}
        for i in range(7):
            row[f"Param_{i + 1}"] = params[i] if i < len(params) else ""
        rows.append(row)

    columns = ["Filename", "Partial accuracy"] + [f"Param_{i + 1}" for i in range(7)]
    return pd.DataFrame(rows, columns=columns)


def build_downstream(result_dir: Path) -> pd.DataFrame:
    rows = []
    for dataset in DOWNSTREAM_DATASETS:
        row = {"data": DOWNSTREAM_DISPLAY_NAMES.get(dataset, dataset)}
        for run in RUNS:
            for cond in CONDITIONS:
                folder = result_dir / f"250509_AllPubchem_Mol_n_{run}_{cond}_{dataset}"
                pred = pd.read_csv(folder / f"{dataset}_pred.csv", header=None)[0]
                true = pd.read_csv(folder / f"{dataset}_prep6.csv", header=None)[1]
                row[f"{cond}{run}"] = round(roc_auc_score(true, pred), 3)
        rows.append(row)

    columns = ["data", "no1", "n1", "no2", "n2", "no3", "n3"]
    return pd.DataFrame(rows, columns=columns)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--result_dir", type=Path, default=Path("result"))
    ap.add_argument("--out_summary", type=Path, default=Path("data/summary_with_params.csv"))
    ap.add_argument("--out_downstream", type=Path, default=Path("data/downstream.csv"))
    args = ap.parse_args()

    summary_df = build_summary_with_params(args.result_dir)
    summary_df.to_csv(args.out_summary, index=False)
    print(f"Wrote {len(summary_df)} rows to {args.out_summary}")

    downstream_df = build_downstream(args.result_dir)
    downstream_df.to_csv(args.out_downstream, index=False)
    print(f"Wrote {len(downstream_df)} rows to {args.out_downstream}")


if __name__ == "__main__":
    main()