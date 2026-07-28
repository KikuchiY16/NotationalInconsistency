# NotationalInconsistency — データ構成とFigure対応表

化学言語モデルにおけるSMILES表記揺れ（notational inconsistency）の影響を検証した研究のFigure生成プロジェクト。`Figure.ipynb` が全Figure/Supplementary Figureを生成し、`data/`・`result/` がその入力データ、`scripts/` が入力データの生成パイプラインにあたる。

## 1. ディレクトリ構成

| パス | 内容 |
|---|---|
| `Figure.ipynb` | 全Figure/Supplementary Figureの生成コード（36セル） |
| `Figure/pdf/` | 最終PDF出力（Fig1-5, Figmain, SuppFig, SuppFig1-7） |
| `scripts/` | データ生成パイプライン（下記2.参照） |
| `data/` | 前処理済みCSV/pickle（234MB, 65ファイル） |
| `result/` | VAEモデルの学習run出力（9.6GB, 644ファイル, 63フォルダ） |

`Figure.ipynb` のコードセルは元の研究環境の絶対パス（`/workspace/...`）をそのまま参照しており、本リポジトリの `data/`・`result/` とはフォルダ構造が一部異なる（後述）。**今回は notebook 側のパス書き換えやフォルダのリネームは行わず、対応関係のドキュメント化のみを行っている。**

## 2. データ生成パイプライン（`scripts/`）

1. **`1_preprocess.py`** — `data/pubchem/Pubchem_chunk_{0,1}.csv` を入力し、RDKitでSMILESを正規化（canonicalize）・原子順序をシャッフルしてランダム化（randomize）。出力: `data/AllPubchem_test_canonical.pkl`, `data/AllPubchem_test_random.pkl`
2. **`2_tokenize.py`** — 正規化/ランダム化済みCSVと語彙ファイル `data/large_vocs.csv` を入力にトークン化pickleを生成
3. **`3_train.py`** — 外部パッケージ `notate`（本リポジトリには同梱されていない）を用いてVAEモデルを学習。`result_dir` に `config.yaml`, `val_score.csv`, `accumulates/{mu,var,latent,dec_output,forced}/`, `checkpoints/`, `models/` を出力する。これが `result/` 配下63フォルダの生成元

## 3. `data/` 全ファイル一覧

```
data/
├── AllPubchem_test_canonical.pkl      # 1_preprocess.py の出力（正規化SMILES）
├── AllPubchem_test_random.pkl         # 1_preprocess.py の出力（ランダム化SMILES）
├── downstream.csv                     # Fig4-a, S4-a が読む予測AUROC集計
├── large_vocs.csv                     # 2_tokenize.py の語彙入力
├── summary_with_params.csv            # Fig3-a, S1-a が読む翻訳精度集計
├── summary_with_params2.csv           # Fig S7-a（3D-removed条件）が読む
├── summary_with_params3.csv           # Fig S7-a（3D-added条件）が読む
├── pubchem/
│   ├── Pubchem_chunk_0.csv            # 1_preprocess.py の入力
│   └── Pubchem_chunk_1.csv
└── MoleculeNet/
    ├── csv/
    │   ├── MoleculeNet_raw/           # Fig2-a, S1-b が読む（14データセット分のcsv）
    │   └── MoleculeNet_3Dremoved/     # Fig2-a が読む（同14データセット分）
    └── pickle/
        ├── Molecule_canon/            # Fig3-c が読む正規化SMILES（14データセット分のpkl）
        └── Molecule_non/              # Fig3-c が読む非正規化SMILES（同14データセット分）
```

`MoleculeNet/csv/`・`MoleculeNet/pickle/` 配下の14データセットは bace, BBBP, clintox, delaney-processed, HIV, Lipophilicity, muv, pcba, qm8, qm9, SAMPL, sider, tox21, toxcast_data。うち `Figure.ipynb` が実際に参照するのは BBBP, clintox, HIV, sider, tox21, toxcast_data の6つ（Fig2-a）または bace, BBBP, clintox, sider, tox21, toxcast_data の6つ（Fig3-c）で、delaney-processed / pcba / qm9 はどのセルからも参照されていない。

## 4. `result/` の構造

63フォルダが `250509_AllPubchem_Mol_n_{1,2,3}_{n,no}_{dataset}` という命名規則に従う。
- `{1,2,3}` = 学習の繰り返し回数（run番号。`downstream.csv`/`summary_with_params.csv` 内の `no1/no2/no3`, `n1/n2/n3` 列に対応する三重測定）
- `{n,no}` = SMILES条件（`n`=Standardized, `no`=Raw）
- `{dataset}` = bace, BBBP, HIV, Lipophilicity, SAMPL, clintox, muv, qm8, sider, tox21, toxcast_data など（run/条件によって組み合わせに欠けあり、合計63フォルダ）

各フォルダの典型的な中身:
- `{dataset}.csv` / `.pkl` / `.png`, `{dataset}_pred.csv`, `{dataset}_prep*.csv`
- `config.yaml`, `val_score.csv`, `important.png`
- `accumulates/{mu,var,latent}/0.npy`（`dec_output/`・`forced/` は常に空）
- `checkpoints/`, `models/`（常に空。学習済み重みは同梱されていない）
- `feature_importances.npy` — n_1_{n,no} × {bace, BBBP, clintox, sider, tox21, toxcast_data} の12フォルダのみに存在

`Figure.ipynb` が実際に読むのは **`250509_AllPubchem_Mol_n_1_{n,no}_{fil}`**（run=1固定）配下の `accumulates/mu/0.npy` と `feature_importances.npy` のみ（Fig3-b/c, Fig4）。n_2/n_3のフォルダ、および11データセット中の5つ（HIV, Lipophilicity, SAMPL, muv, qm8）はノートブックのどのセルからも直接読まれていない（`downstream.csv` 等の集計CSVの生成元になっている可能性が高い）。

## 5. Figure別データ対応表

### Figure 1（Fig1.pdf）— 化学言語モデルにおけるSMILES表記のリテラチャーサーベイ

| パネル | 内容 | データ |
|---|---|---|
| 1-a | スクリーニングプロセス（PRISMA風フロー図） | コード無し |
| 1-b | 円グラフ（正規化手法の内訳） | コード内にハードコードした集計値（`x = [32.1, 4.4, 6.0, 6.0, 51.5]`）。文献調査の集計結果を直接埋め込み。(Notionから自力で計算) 出力: `fig1b.pdf` |

### Figure 2（Fig2.pdf）— 公開データセットにおけるSMILES表記揺れの実態

| パネル | 内容 | データ | ローカル |
|---|---|---|---|
| 2-a | データセット横断での構文バリエーション数の分布（ヒストグラム） | `MoleculeNet_raw/{mol}.csv` と `MoleculeNet_3Dremoved/{mol}.csv`（BBBP, clintox, HIV, sider, tox21, toxcast_data） | ✅ `data/MoleculeNet/csv/` 配下（ネスト位置のみ相違） |
| 2-b | 構文バリエーションの具体例 | コード無し（手作業で選んだ例） | — |
| 2-c | 異性体バリエーションの具体例 | コード無し（手作業で選んだ例） | — |

### Figure 3（Fig3.pdf）— SMILES表記の違いが潜在表現に与える影響

| パネル | 内容 | データ | ローカル |
|---|---|---|---|
| 3-a | Raw/Standardized SMILES間での翻訳精度の棒グラフ | `summary_with_params.csv` | ✅ `data/summary_with_params.csv` |
| 3-b | 潜在表現のt-SNE可視化（データセットごと） | `result_ADME/250509_AllPubchem_Mol_n_1_{n,no}_{fil}/accumulates/mu/0.npy`（bace, BBBP, clintox, sider, tox21, toxcast_data） | ✅ `result/250509_AllPubchem_Mol_n_1_{n,no}_{fil}/accumulates/mu/0.npy` |
| 3-c | 正規化Levenshtein距離と潜在表現の差のスキャッター | 上記 `mu/0.npy` ＋ `Molecule_canon/{fil}.pkl`, `Molecule_non/{fil}.pkl` | ✅ `mu/0.npy` は同上、pklは `data/MoleculeNet/pickle/Molecule_canon\|non/` |

補足: 3-bと同じデータソースを異なる乱数シード（`random_state=72`）で再計算したセルが `figS3_tsne_*` として保存されている（本文markdownの「3-b (SI 2,3)」に対応する頑健性チェック）。

### Figure 4（Fig4.pdf）— 物性予測タスクにおける直感に反する頑健性

| パネル | 内容 | データ | ローカル |
|---|---|---|---|
| 4-a | 予測AUROCの棒グラフ | `downstream.csv`（`no1-3`列=Raw, `n1-3`列=Standardized） | ✅ `data/downstream.csv` |
| 4-b, 4-c, 4-d, 4-e | 潜在特徴量の差分ヒストグラム（Selected Features vs All Features） | Fig3-bと同じ `mu/0.npy` ペア。データセットごとに寄与の大きい特徴量インデックスを使用（bace, sider, tox21, toxcast_data） | ✅ `result/.../accumulates/mu/0.npy` |
| 4-f | Fisher正確検定によるlog p値の棒グラフ | `result_ADME/.../feature_importances.npy`（bace, sider, tox21, toxcast_data） | ✅ `result/250509_AllPubchem_Mol_n_1_{n,no}_{adme}/feature_importances.npy` |

### Figure 5（Fig5.pdf）— clinTox における Kekulé/芳香族表記の不一致由来の交絡

| パネル | 内容 | データ | ローカル |
|---|---|---|---|
| 5-a | K/A（Kekulé/Aromatic）不一致を示すSMILES例 | コード無し | — |
| 5-b | clinToxデータセットの正例・負例分布 | コード無し | — |
| 5-c | Raw SMILESで学習したモデルのROC曲線 | `2406_paper/clintox_predict.csv`（`smiles`, `Y`, `predict`列） | ❌ トップレベル集約版は無し（`result/250509_AllPubchem_Mol_n_*_*_clintox/clintox_predict.csv` はrun単位で存在するが別物） |
| 5-d | ROC曲線早期領域でのK/A不一致化合物の濃縮を示すランニングサム plot | 同上 `clintox_predict.csv` | ❌ 同上 |

### Supplementary Figure 1（SuppFig1.pdf）— Raw/Standardized間のスコア差

| パネル | 内容 | データ | ローカル |
|---|---|---|---|
| S1-a | Partial accuracyのフォレストプロット（MoleculeNet, 効果量） | `summary_with_params.csv`（Fig3-aと同一ソース） | ✅ `data/summary_with_params.csv` |
| S1-b | 平均正規化Levenshtein距離の棒グラフ | `MoleculeNet_raw/{file}.csv` と `MoleculeNet_standardized/{file}.csv` | ⚠️ raw側は`data/MoleculeNet/csv/MoleculeNet_raw/`にあるが、**`MoleculeNet_standardized/`はローカルに無し** |
| S1-c | TDCベンチマークでのPartial accuracy棒グラフ | `2406_paper/output2.csv` と `output_ADME.csv`（19種のADME/Toxタスク） | ❌ 無し |

### Supplementary Figure 4（SuppFig4.pdf）— Raw/Standardized間のAUROC差

| パネル | 内容 | データ | ローカル |
|---|---|---|---|
| S4-a | AUROC効果量のフォレストプロット（MoleculeNet） | `downstream.csv`（Fig4-aと同一ソース） | ✅ `data/downstream.csv` |
| S4-b | TDCベンチマークでのAUROC棒グラフ | `2406_paper/n_no.csv` と `ADME_pre.csv` | ❌ 無し |

### Supplementary Figure 5（SuppFig5.pdf）— BBBPデータセットにおけるK/A表記不一致の予測性能への影響

| パネル | 内容 | データ | ローカル |
|---|---|---|---|
| S5-a | BBBPデータセットの正例・負例分布 | コード無し | — |
| S5-b | Raw SMILESで学習したモデルのROC曲線 | `2406_paper/BBBP_predict.csv` | ❌ 無し（`result/.../BBBP_pred.csv`はrun単位の別ファイル） |
| S5-c | K/A不一致化合物の濃縮を示すランニングサム plot | 同上 `BBBP_predict.csv` | ❌ 無し |

### Supplementary Figure 7（SuppFig7.pdf）— 立体化学アノテーションが翻訳タスクに与える影響

| パネル | 内容 | データ | ローカル |
|---|---|---|---|
| S7-a | Standardized / 3D-added / 3D-removed SMILESでの翻訳精度棒グラフ | `summary_with_params3.csv`（3D-added）, `summary_with_params2.csv`（3D-removed） | ✅ `data/summary_with_params{2,3}.csv` |
| S7-b | 3D-added条件での翻訳誤りTop10 | `2403_SMARTS/tox_processed_normal.csv`, `2406_paper/large_vocs_true.csv` | ❌ 無し |
| S7-c | 3D-removed条件での翻訳誤りTop10 | `2403_SMARTS/tox_reset_normal.csv`, `large_vocs_true.csv` | ❌ 無し |
| S7-d | （3D-removed, フィルタ済み語彙版）翻訳誤りTop10 | `2403_SMARTS/tox_reset.csv`, `tox_normal.csv`, `tox_processed.csv`, `tox_reset_normal.csv`, `large_vocs_true.csv` | ❌ 無し |
| S7-e | 再構成誤りの代表例 | コード無し | — |

### Fig S8（SuppFig.pdf）— GRU-VAEモデルでの追試

| 内容 | データ | ローカル |
|---|---|---|
| Raw/Standardized潜在表現のt-SNE（BBBP, GRUモデル） | `clmpy_miyabi/.../260119_GRU_VAE/BBBP/{stand,raw}/encoded.csv` | ❌ 無し |
| Partial accuracy棒グラフ（GRUモデル） | `2406_paper/summary_with_params_GRU_2.csv` | ❌ 無し |
| AUROC棒グラフ（GRUモデル） | `2406_paper/downstream_gru_s.csv` | ❌ 無し |

## 6. 欠損データ一覧（要追加取得）

`Figure.ipynb` が参照するが、現状 `data/`・`result/` には存在しないもの:

- `MoleculeNet_standardized/{file}.csv`（S1-b用の標準化SMILES）
- `2403_SMARTS/tox_processed_normal.csv`, `tox_reset_normal.csv`, `tox_reset.csv`, `tox_normal.csv`, `tox_processed.csv`（S7-b/c/d）
- `clmpy_miyabi/.../260119_GRU_VAE/BBBP/{stand,raw}/encoded.csv`（Fig S8）
- `2406_paper/output2.csv`, `output_ADME.csv`, `n_no.csv`, `ADME_pre.csv`（S1-c, S4-b, TDCベンチマーク）
- `2406_paper/downstream_gru_s.csv`, `summary_with_params_GRU_2.csv`（Fig S8）
- `2406_paper/clintox_predict.csv`, `BBBP_predict.csv`（トップレベル集約版。run単位のファイルは`result/`にあるが別物）
- `2406_paper/large_vocs_true.csv`（`data/large_vocs.csv`という類似名のファイルはあるが、内容が同一かは未確認）

## 7. 補足

- `Figure/pdf/` には上記以外に `Figmain.pdf` と `SuppFig2.pdf`, `SuppFig3.pdf`, `SuppFig6.pdf` が存在するが、`Figure.ipynb` 内に対応するコードは見つからなかった（別ノートブック・別途手作業で作成されたものと考えられる）。
- 本READMEは現状のファイル配置を変更せず、対応関係のみを記録したもの。`Figure.ipynb` のパスを本リポジトリの `data/`・`result/` に向けて書き換える場合は、上記4./5.の対応関係を参照すること。