# Potential Intrusion and Anomaly Detection Using Transfer Learning

**Author:** Md. Jihadul Islam — B.Sc. in Computer Science and Engineering, Daffodil International University (DIU)
**Supervisor:** Abdullah Al-Amin, Lecturer, Dept. of CSE, DIU · **Co-supervisor:** Md. Ashraful Islam Talukder, Lecturer, Dept. of CSE, DIU

Network intrusion detectors do well on attacks they were trained on but become unreliable when a new attack group appears. Collecting enough labels to retrain is expensive, and fine-tuning can make a model forget the attacks it already knew. This project asks **when transfer learning actually helps** an intrusion detector that has only a few labelled examples of a new attack group, and tests ways to keep what the source model already learned.

![Pipeline](figures/pipeline.png)

## What was done

- **Balanced-TL**: a multilayer perceptron pretrained on source traffic, then fine-tuned on the target attack group with **training-only minority oversampling**, so the few new attack examples are not drowned out by benign traffic.
- **Source replay**: mixing a small sample of source data into fine-tuning to reduce forgetting of earlier attacks.
- **Zero-day extension**: combining the source detector with benign-trained anomaly detectors to flag attacks that no labelled example covers.
- **Strong baselines**: ordinary transfer learning, the same network trained from scratch, and a target-only XGBoost model, all given the same labelled target flows.

**Datasets:** CIC-IDS2017, CSE-CIC-IDS2018 and UNSW-NB15 (public; not included in this repository).
**Protocol:** twelve within-dataset, leave-one-attack-group-out tasks; seven target folds; at most 150 labelled attack examples per fold.

## Results

| Finding | Result |
|---|---|
| Mean target F1, Balanced-TL | **0.781** |
| Mean target F1, ordinary transfer learning | 0.759 |
| Mean target F1, XGBoost baseline | 0.810 (strongest overall) |
| Source replay (4-fold study): target F1 | ≈ 0.786 |
| Source replay: mean source average precision after adaptation | **0.818 → 0.977** |
| Zero-day hybrid with anomaly detectors | no consistent improvement over the source detector |

**Takeaways:** balanced fine-tuning beats ordinary transfer learning on average, and replay clearly protects what the source model already knew. A strong tree-based baseline is still essential, performance differs sharply by attack family (the ordered Scan/Bot split is much harder), and the zero-day extension is reported as a negative result.

![Main results](figures/main_heatmap.png)
![Source retention with replay](figures/retention_ap.png)

**Earlier cross-dataset experiment (Phase I, one seed):** a network pretrained on CIC-IDS2017 and adapted to UNSW-NB15 through a trainable feature adapter reached F1 0.9232, against 0.9109 for the same network trained from scratch.

## Repository layout

```
notebooks/
  01_Final_Transfer_Learning_Study.ipynb      reproducible study: when does transfer help?
  02_BalancedTL_MultiDataset_Hybrid.ipynb     Balanced-TL across datasets + hybrid zero-day detector
  03_BalancedTL_7fold_CV_3Datasets.ipynb      main 7-fold protocol on three datasets
  04_BalancedTL_Replay_CrossTime_Fixes.ipynb  replay, cross-time split, hybrid table
  05_ExpB_Detection_Few_Labels.ipynb          detection experiments under few target labels
  kaggle/                                     earlier Kaggle experiments (port scan, CIC <-> UNSW transfer)
demo/        Streamlit app and FastAPI service for scoring flow features (see demo/README.md)
results/     result tables (per-run CSVs, forgetting, cross-time split, source CV, summary stats)
figures/     figures used in the report
```

## How to run

The notebooks are written for **Kaggle**. Create a notebook, attach CIC-IDS2017, CSE-CIC-IDS2018 and UNSW-NB15 as input datasets, upload a notebook from `notebooks/`, enable a GPU if available, and choose **Run All**. Each notebook finds the dataset folders automatically and explains its settings in the first cells.

Main libraries: Python, TensorFlow/Keras, scikit-learn, XGBoost, imbalanced-learn, pandas, NumPy, Matplotlib.

The demo runs locally:

```bash
cd demo
pip install -r requirements.txt
python train.py --data-dir data/cicids2017 ...   # one-time model rebuild, see demo/README.md
streamlit run app.py                             # web interface
uvicorn api:app --port 8000                      # REST API
```

## Limitations

The demo supports Scratch, TL and XGBoost for an earlier CIC experiment and is not a validated production IDS. Some aggregate results were recomputed from saved CSV files because the original logs of the main folds and the zero-day runs were not kept.
