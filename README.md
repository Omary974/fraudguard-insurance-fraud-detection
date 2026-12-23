# FraudGuard

FraudGuard is a Streamlit research app for prioritizing insurance claims for review. It uses mutual information to rank features, Pearson correlation to filter redundant numerical features, and smoothed historical rates to score claims. Isolation Forest provides a separate view of unusual claims.

![FraudGuard dashboard showing aggregate course dataset evaluation](screenshots/phase12c-course-dashboard.png)

## Run locally

Use Python 3.13. Open a terminal in the folder containing `app.py`.

### Windows PowerShell

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-gui.txt
.\.venv\Scripts\python.exe -B -m streamlit run app.py --server.address 127.0.0.1
```

With an existing environment and dependencies, run only the last command.

### macOS or Linux

```sh
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements-gui.txt
.venv/bin/python -B -m streamlit run app.py --server.address 127.0.0.1
```

Open [FraudGuard on localhost](http://127.0.0.1:8501). Press `Ctrl+C` in the terminal to stop the app.

## Try the app

Obtain a sample CSV and place it beside `app.py`, or use a labeled claims CSV you are authorized to analyze. The public repository excludes both raw datasets. [Dataset sources and checksums](DATASETS.md)

| Sample CSV | Target column | Positive label |
|---|---|---|
| `insurance_claims.csv` | `fraud_reported` | `Y` |
| `fraud_oracle.csv` | `FraudFound_P` | `1` |

1. In **Train Dataset**, upload a CSV, confirm the target and positive label, and click **Train & Analyze**. **Advanced settings** includes Isolation Forest for anomaly detection.
2. Open **Dashboard** for the dataset profile and evaluation. **Data Mining Analytics** shows the correlation matrix, mutual information rankings, and feature selection decisions.
3. Use **Analyze Claim** for an individual score and feature contributions, or **Batch Analysis** to score a compatible CSV and export all results or flagged claims. Batch scoring accepts CSVs without target labels.

## Study results

| Held-out dataset | Detector | F1 | ROC-AUC | Average precision |
|---|---|---:|---:|---:|
| Course claims, 200 records | Conservative MI-weighted scorer | 0.6792 | 0.7913 | 0.5623 |
| Oracle, 3,084 records | Training-tuned MI-weighted scorer | 0.2541 | 0.8001 | 0.1528 |

Both held-out partitions were examined during prior research. Oracle precision was 16.2%, so most flagged records were legitimate. The scores are uncalibrated and support human review. [Full evaluation, nested validation, and limitations](FINAL_AUDIT.md)

## Project layout

| Path | Purpose |
|---|---|
| `app.py`, `training_setup.py` | Streamlit interface and training configuration |
| `pipeline.py`, `detection.py`, `adaptive_detection.py` | Data preparation, feature selection, scoring, and evaluation |
| `analysis.ipynb`, `phase12b.py` | Academic notebook and reproducible ablation runner |
| `phase12b_results/` | Experiment configuration, split manifests, and summary results |
| `test_*.py` | Backend and Streamlit regression tests |

## Tests and research

Use your virtual environment's Python for these commands. The core tests use generated fixtures. Download both sample datasets for the full regression suite. Course detector fixtures can be fitted locally when the historical model files are absent.

```sh
python -B -m unittest discover -v
```

For the academic notebook, install the notebook dependencies, then launch JupyterLab. Run all cells to rebuild the figures and tables from the course CSV.

```sh
python -m pip install -r requirements-notebook.txt
python -m jupyterlab analysis.ipynb
```

The [Phase 12B report](PHASE_12B.md) and [course eligibility audit](PHASE_12B_ELIGIBILITY_AUDIT.md) include the exact experiment commands. [Dataset terms](DATASETS.md) apply to the CSVs separately from the source code.
