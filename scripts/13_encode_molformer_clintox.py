# scripts/13_encode_molformer_clintox.py
"""
Encode the same 4 clintox SMILES sets used for the Transformer-VAE mu
comparison (all-Kekulized, all-Aromatic, natural n/Standardized, natural
no/Raw) with the pretrained MolFormer-XL (ibm/MolFormer-XL-both-10pct),
using the [CLS]-style pooler_output (768-dim) as the latent representation.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

BASE = Path(r"c:\Users\uosix\claude\NotationalInconsistency\data\clintox_biased")
OUT_DIR = Path(r"c:\Users\uosix\claude\NotationalInconsistency\result\clintox_biased_encode\molformer")

SOURCES = {
    "natural-n": BASE / "clintox_natural_n.csv",
    "natural-no": BASE / "clintox_natural_no.csv",
}

BATCH_SIZE = 32


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained("ibm/MolFormer-XL-both-10pct", trust_remote_code=True)
    model = AutoModel.from_pretrained("ibm/MolFormer-XL-both-10pct", trust_remote_code=True)
    model.eval()

    for name, path in SOURCES.items():
        df = pd.read_csv(path)
        smiles = df["smiles"].tolist()
        embs = []
        with torch.no_grad():
            for i in range(0, len(smiles), BATCH_SIZE):
                batch = smiles[i:i + BATCH_SIZE]
                inputs = tok(batch, padding=True, truncation=True, return_tensors="pt")
                out = model(**inputs)
                embs.append(out.pooler_output.numpy())
                if (i // BATCH_SIZE) % 10 == 0:
                    print(f"{name}: {i}/{len(smiles)}")
        emb = np.concatenate(embs, axis=0)
        out_path = OUT_DIR / f"{name}.npy"
        np.save(out_path, emb)
        print(f"{name}: wrote {emb.shape} -> {out_path}")


if __name__ == "__main__":
    main()
