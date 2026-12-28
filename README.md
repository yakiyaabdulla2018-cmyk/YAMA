# Assignment 2 — Operation Night Shift

Two offline classifiers use URL strings and HDFS event sequences. No URL is visited or resolved.

## Setup

Use Python 3.15.3, the version used for the recorded run, and install the pinned dependencies. The pinned NumPy and scikit-learn versions require Python 3.12 or newer; a fresh installation has not been verified in this project:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Place the extracted files at these paths (the datasets are excluded from Git):

```text
datasets/PhiUSIIL_Phishing_URL_Dataset.csv
datasets/preprocessed/Event_traces.csv
datasets/preprocessed/anomaly_label.csv
datasets/preprocessed/HDFS.log_templates.csv
```

The source archives are [UCI PhiUSIIL](https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset) and [Loghub HDFS_v1](https://zenodo.org/records/8196385). Use the data only under their stated terms and cite the sources in the report.

Run the notebooks in order from the project directory: `part1_phishing.ipynb`, `part2_logs.ipynb`, then `part3_handover.ipynb`. The notebooks create `artifacts/` checkpoints and baselines, and save predictions. Training is CPU-intensive. Decisions are made on validation data; the held-out test results are for final reporting, not model selection.

## Prediction

After training, input must contain exactly one column named `url` or `events`. Event values can be space-separated (for example `E5 E22 E5`) or bracketed comma-separated event IDs. The output preserves the input columns and adds the positive-class probability `score` and the validation-threshold decision `alert`.

```powershell
python predict.py redteam_urls.csv redteam_predictions.csv
python predict.py test_blocks.csv test_blocks_predictions.csv
```

`artifacts/url_cnn.pt` and `artifacts/log_gru.pt` include the train-only vocabulary, length limit, model weights, and validation threshold. The baseline files are serialized with joblib and must only be loaded from trusted sources.

The assignment permits generative AI only if the instructor allows it. Disclose its actual use and the team contributions in the report; all team members must understand the code and results.

The recorded run used Python 3.15.3; exact package versions and SHA-256 hashes are in `manifest.json`. The submission archive and report use 'Team' as a placeholder: replace it with the team name, and fill in the contributions and commit hashes in Appendix B before submission.

