# Intrusion Detection with Transfer Learning: localhost demo

Deploys the thesis' strongest result, **Exp B (B_day), CIC-IDS2017, 10 % label budget**, as a local web app and API.

| Model | What it is | F1, thesis seed 42 | F1, 10-seed mean (Table 4.2) |
|---|---|---|---|
| XGBoost (target-only) | Trained only on the few target labels | 0.955 | **0.956** (best detector) |
| Transfer learning | Thesis source network fine-tuned (dense_1 frozen, lr 3e-4) | 0.900 | 0.904 |
| Scratch DNN | Same network, random initialisation | 0.663 | 0.760 |

All three get the same labelled target flows. Fine-tuning beats Scratch (finding F1: transfer helps inside one network),
but target-only XGBoost is still best (finding F3).

The code mirrors `1_MAIN_Thesis_COMPLETE.ipynb` (cells 2, 3, 7, 13): the same `fe_cic` features, `Preproc`,
70/15/15 splits, label subsets, seeds, layer freezing, XGBoost settings and validation-F1 thresholds.

`thesis/` holds three files from your MAIN results:
- `cmp_src_B_day.keras`: the exact source network used for Exp B (48 inputs). TL fine-tunes this one, so the slow
  source pretraining is skipped.
- `cmp_src_B_day_xgb.json`: the source XGBoost used for the thesis' XGB TL arm (used by `experiment.py`).
- `all_runs_complete.csv`: the logged runs. `train.py` prints the logged F1 next to the rebuilt one.

## 1. Install

```bash
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Linux / macOS
pip install -r requirements.txt
```

## 2. Get the data

Download **dhoogla/cicids2017** from Kaggle (the copy used in the thesis). Put the 8 parquet files directly in one
folder, e.g. `data/cicids2017/`.

## 3. Rebuild the three deployable models (one time)

The thesis logged only the scores of the Exp B target models, not the models themselves, so this step retrains them.

```bash
python train.py --data-dir data/cicids2017 --source-model thesis/cmp_src_B_day.keras --runs-csv thesis/all_runs_complete.csv
```

It needs about 8 GB of RAM. Most of the time goes to loading 2.3 M flows; the target models train on about 22,500 flows.
It checks the thesis counts (2,199,213 rows after de-duplication, 2,179 unseen attacks, 48 features) and stops if the
features do not match the source network.

Expect XGBoost to be very close to the logged 0.955. The DNN scores may move by a few hundredths, because training
on a CPU is not bit-identical to the Kaggle GPU run. Other options: `--seed 101` (any thesis seed) and `--frac 0.05`.

Output in `models/`: `xgboost.json`, `tl.keras`, `scratch.keras`, `preproc.joblib`, `meta.json` (thresholds and metrics)
and `sample_flows.csv` (3,000 held-out target test flows for the demo).

## 4. Run on localhost

Dashboard (for the defense):

```bash
streamlit run app.py
```
Open http://localhost:8501. Use the bundled sample, or upload a CIC-IDS2017-style CSV/Parquet (dhoogla names or the
original MachineLearningCVE names). If the file has a `Label` column, the app shows F1, FPR and confusion counts for
each model. The threshold sliders show the false-alarm trade-off.

REST API (optional):

```bash
uvicorn api:app --port 8000
```
Open http://localhost:8000/docs. Endpoints: `GET /health`, `GET /info`, `POST /predict` (JSON flows),
`POST /predict_csv` (file upload).

```bash
curl -X POST "http://localhost:8000/predict_csv?model=all" -F "file=@models/sample_flows.csv"
```

## 5. Experiment pipeline: proposed models and class balancing

`experiment.py` runs new arms under the **same Exp B protocol** as the thesis: same splits, seeds, label subsets,
validation-F1 thresholds and locked test set. `analyze.py` then gives the thesis-style statistics.

| Arm | What it tests |
|---|---|
| `Scratch`, `TL`, `XGB`, `XGB_TL` | Thesis baselines, rebuilt (compared with your log automatically) |
| `HYB_src` (proposed) | XGBoost on the 48 features **plus** the 32-unit embedding of the saved source network |
| `HYB_tl` (proposed) | Same, embedding taken from the fine-tuned TL network |
| `EMB_src` (ablation) | XGBoost on the source embedding only |
| `AVG` (proposed) | Average of TL and XGBoost probabilities |
| `+ros`, `+smote`, `+smote_tomek`, `+undersample` | Resample the **training subset** to attack:benign = `--ratio` (default 1:5); class weights off |
| `+family_mean` | Oversample each attack family below the mean family count up to the mean; class weights on |
| `+focal` | DNN only: focal loss (gamma 2) with class weights |

Validation and test always keep the real class ratio.

```bash
python experiment.py --data-dir data/cicids2017 \
    --source-model thesis/cmp_src_B_day.keras --source-xgb thesis/cmp_src_B_day_xgb.json --out results
python analyze.py --runs results/runs.csv --thesis-csv thesis/all_runs_complete.csv
```

- The defaults are the thesis Exp B design: 10 seeds (42 … 909), budgets 5 % and 10 %, 18 arms, so 360 runs.
- Each result is saved as soon as it finishes. If you stop the run, starting the same command again continues
  where it stopped. After the first run, the prepared data is cached in `results/expb_cache.npz`, so `--data-dir`
  is no longer needed.
- For a quick first look, try `--seeds 42,101,202 --fracs 0.10`. You can choose arms with
  `--arms "XGB,TL,HYB_src,XGB+smote"`, change the resampling ratio with `--ratio 0.1`, and use the 64-unit
  embedding with `--emb-layer mlp_dense_2`.
- The neural arms take most of the time. The full grid can take several hours on a laptop CPU, and is faster
  on a Kaggle GPU.

`analyze.py` writes the following next to `runs.csv`:
- `summary.csv`: mean ± sd over seeds for F1, MCC, PR-AUC, ROC-AUC, FPR, recall and precision.
- `paired_tests.csv`: every arm vs `XGB` and vs `TL` on matching seeds, with mean difference, 95 % CI, wins,
  paired t-test, Wilcoxon and **global Holm** correction (as in the thesis).
- `per_family_summary.csv`: recall per attack family (Brute Force, XSS, Infiltration, SQL Injection).
- `thesis_check.csv`: rebuilt Scratch / TL / XGB / XGB TL vs your logged values for the same seeds.
- `report.md`: all of the above as tables you can paste into the report.

A proposed arm only counts as an improvement if it beats **XGB** (not only Scratch) after Holm correction.
If none does, that confirms the thesis finding and is still a valid result.

## Notes and limits (same as the thesis)

- Thresholds come from target validation labels, never from test data.
- The target attack families were absent from source pretraining, but they do appear in the few target labels. This
  is few-shot adaptation, not zero-day detection.
- Cross-network transfer (e.g. to UNSW-NB15 or CSE-CIC-IDS2018) was neutral or harmful in the thesis. Do not expect this
  model to keep its accuracy on traffic from another network.
- This is a research demo, not a production IDS.

`tests/make_fake_data.py` makes small fake files only to check that the code runs (run `train.py` or
`experiment.py` without `--source-model` on them). Their numbers mean nothing.

## Files

| File | Role |
|---|---|
| `detector.py` | `fe_cic`, `Preproc`, input handling, `Detector` used by the app and API |
| `expb.py` | Exp B data preparation and model helpers copied from the MAIN notebook |
| `train.py` | Builds the 3 deployable models in `models/` |
| `experiment.py`, `analyze.py` | Experiment pipeline and statistics |
| `app.py`, `api.py` | Localhost dashboard and REST API |
| `thesis/` | Your saved source DNN and source XGBoost for Exp B, and the logged runs |
