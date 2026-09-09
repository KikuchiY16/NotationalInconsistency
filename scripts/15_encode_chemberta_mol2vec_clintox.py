# scripts/15_encode_chemberta_mol2vec_clintox.py
"""
Encode the same 4 clintox SMILES sets (all-Kekulized, all-Aromatic,
natural-n/Standardized, natural-no/Raw) with:
- ChemBERTa (DeepChem/ChemBERTa-77M-MLM): CLS-token (position 0) of
  last_hidden_state, 384-dim. (pooler_output is untrained/random for this
  checkpoint, so it is not used.)
- Mol2Vec (pretrained model_300dim.pkl, Morgan-substructure word2vec):
  sum of substructure-identifier vectors per molecule, 300-dim, per the
  original mol2vec convention (sentences2vec with unseen substructures
  either skipped or mapped to <UNK> if present in vocab).
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer
from rdkit import Chem
from gensim.models import word2vec
from mol2vec.features import mol2alt_sentence, MolSentence

BASE = Path(r"c:\Users\uosix\claude\NotationalInconsistency\data\clintox_biased")
OUT_DIR = Path(r"c:\Users\uosix\claude\NotationalInconsistency\result\clintox_biased_encode")
MOL2VEC_MODEL = Path(r"c:\Users\uosix\claude\NotationalInconsistency\models_external\mol2vec_model_300dim.pkl")

SOURCES = {
    "all-Kekulized": BASE / "clintox_kekulized.csv",
    "all-Aromatic": BASE / "clintox_aromatic.csv",
    "natural-n": BASE / "clintox_natural_n.csv",
    "natural-no": BASE / "clintox_natural_no.csv",
}

BATCH_SIZE = 32


def encode_chemberta(smiles_by_name):
    out_dir = OUT_DIR / "chemberta"
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained("DeepChem/ChemBERTa-77M-MLM")
    model = AutoModel.from_pretrained("DeepChem/ChemBERTa-77M-MLM")
    model.eval()

    for name, smiles in smiles_by_name.items():
        embs = []
        with torch.no_grad():
            for i in range(0, len(smiles), BATCH_SIZE):
                batch = smiles[i:i + BATCH_SIZE]
                inputs = tok(batch, padding=True, truncation=True, return_tensors="pt")
                out = model(**inputs)
                cls = out.last_hidden_state[:, 0, :]  # <s> token
                embs.append(cls.numpy())
                if (i // BATCH_SIZE) % 10 == 0:
                    print(f"[ChemBERTa] {name}: {i}/{len(smiles)}")
        emb = np.concatenate(embs, axis=0)
        out_path = out_dir / f"{name}.npy"
        np.save(out_path, emb)
        print(f"[ChemBERTa] {name}: wrote {emb.shape} -> {out_path}")


def sentences2vec_gensim4(sentences, model, unseen=None):
    """gensim>=4.0-compatible reimplementation of mol2vec.features.sentences2vec
    (the original uses the removed `model.wv.vocab` attribute)."""
    keys = set(model.wv.key_to_index.keys())
    size = model.wv.vector_size
    unseen_vec = model.wv[unseen] if unseen and unseen in keys else None
    vecs = []
    for sentence in sentences:
        word_vecs = []
        for word in sentence.sentence if hasattr(sentence, "sentence") else sentence:
            if word in keys:
                word_vecs.append(model.wv[word])
            elif unseen_vec is not None:
                word_vecs.append(unseen_vec)
        if word_vecs:
            vecs.append(np.sum(word_vecs, axis=0))
        else:
            vecs.append(np.zeros(size, dtype=np.float32))
    return np.array(vecs)


def encode_mol2vec(smiles_by_name):
    out_dir = OUT_DIR / "mol2vec"
    out_dir.mkdir(parents=True, exist_ok=True)
    m2v = word2vec.Word2Vec.load(str(MOL2VEC_MODEL))
    has_unk = "UNK" in m2v.wv.key_to_index

    for name, smiles in smiles_by_name.items():
        mols = [Chem.MolFromSmiles(s) for s in smiles]
        n_failed = sum(m is None for m in mols)
        if n_failed:
            print(f"[Mol2Vec] {name}: {n_failed} SMILES failed to parse (encoded as zero vector)")
        sentences = [MolSentence(mol2alt_sentence(m, radius=1)) if m is not None else MolSentence([])
                     for m in mols]
        vecs = sentences2vec_gensim4(sentences, m2v, unseen="UNK" if has_unk else None)
        vecs = np.asarray(vecs, dtype=np.float32)
        out_path = out_dir / f"{name}.npy"
        np.save(out_path, vecs)
        print(f"[Mol2Vec] {name}: wrote {vecs.shape} -> {out_path}")


def main():
    smiles_by_name = {name: pd.read_csv(path)["smiles"].tolist() for name, path in SOURCES.items()}
    encode_chemberta(smiles_by_name)
    encode_mol2vec(smiles_by_name)


if __name__ == "__main__":
    main()
