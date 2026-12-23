# Dataset sources and verification

Both project CSVs were matched byte for byte against the version 1 publisher downloads during the audit. Put both files beside `app.py` before running the full test suite or notebook. Keep their original row order and byte encoding for exact split and audit reproduction.

| File | Source | Shape and target | Publisher license |
|---|---|---|---|
| `insurance_claims.csv` | [Auto Insurance Claims Data, uploaded by Bunty Shah](https://www.kaggle.com/datasets/buntyshah/auto-insurance-claims-data) | 1,000 rows, 40 columns. Target `fraud_reported`, positive label `Y`. | The [publisher metadata](https://www.kaggle.com/api/v1/datasets/view/buntyshah/auto-insurance-claims-data) lists the license as **Unknown**. Obtain this CSV separately through the publisher. |
| `fraud_oracle.csv` | [Vehicle Insurance Claim Fraud Detection, uploaded by shivamb](https://www.kaggle.com/datasets/shivamb/vehicle-claim-fraud-detection) | 15,420 rows, 33 columns. Target `FraudFound_P`, positive label `1`. | The [publisher metadata](https://www.kaggle.com/api/v1/datasets/view/shivamb/vehicle-claim-fraud-detection) lists **CC0: Public Domain**. |

## Download the sample CSVs

1. Open the [official course dataset page](https://www.kaggle.com/datasets/buntyshah/auto-insurance-claims-data) and download the dataset archive. Use your Kaggle account if the site requests sign-in. The [publisher ZIP endpoint](https://www.kaggle.com/api/v1/datasets/download/buntyshah/auto-insurance-claims-data) also returned the verified archive during this audit.
2. Extract `insurance_claims.csv` from the archive. Place it next to `app.py` and `analysis.ipynb`. Keep the downloaded file as-is in order to preserve the original split and checksum.
3. Verify the SHA-256 checksum below. To replace a missing Oracle copy, use the [official Oracle ZIP endpoint](https://www.kaggle.com/api/v1/datasets/download/shivamb/vehicle-claim-fraud-detection) and extract `fraud_oracle.csv` to the same folder.

| File | SHA-256 |
|---|---|
| `insurance_claims.csv` | `be11b9370c0cda353a4519832803d07bb90a494e91dfd9d56a85aa4093ba5378` |
| `fraud_oracle.csv` | `8b6aa59764ef4f8b058598d3e8f325ef3623f52f4b1cd4ef946baeb5ccfa9a6` |

Windows PowerShell

```powershell
Get-FileHash -Algorithm SHA256 .\insurance_claims.csv, .\fraud_oracle.csv
```

macOS

```sh
shasum -a 256 insurance_claims.csv fraud_oracle.csv
```

Linux

```sh
sha256sum insurance_claims.csv fraud_oracle.csv
```

The public notebook has cleared cell outputs. Use the original course CSV to regenerate them locally.
