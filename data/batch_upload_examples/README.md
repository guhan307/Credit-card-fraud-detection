# Batch CSV Upload: Example Files

Upload these on **New Transaction → Batch CSV Transaction Upload**.

The rows are real transactions from the Kaggle dataset's **test split**, so the model never saw them during training.
The `Class` column holds the true answer (0 = genuine, 1 = fraud). The app ignores it, so you can use it to check the predictions.

| File | Rows | Actual fraud | Model result | What it tests |
|---|---|---|---|---|
| `01_all_genuine_25_rows.csv` | 25 | 0 | 0 flagged | Clean batch: no alerts, no email |
| `02_realistic_mix_100_rows.csv` | 100 | 2 | 0 flagged | Normal day's traffic (~2% fraud); shows the model can miss fraud |
| `03_high_fraud_40_rows.csv` | 40 | 30 | 22 caught | Attack batch: many alerts plus an admin email |
| `04_no_transaction_id_30_rows.csv` | 30 | 5 | 4 caught | No `transaction_id` column, so IDs are auto-generated |
| `05_large_batch_2000_rows.csv` | 2000 | 40 | 34 caught, 2 false alarms | Maximum batch size (2,000-row limit) |
| `06_high_value_50_rows.csv` | 50 | 8 | 5 caught | Only transactions of $500 or more |

**Note:** files 01, 02, 03, 05 and 06 have fixed transaction IDs, so each can be uploaded **only once**. A second upload is rejected with *"Transaction ID(s) already exist"*, which also shows duplicate protection working. File 04 can be uploaded any number of times.

To regenerate (for example after retraining): `python ml/generate_batch_examples.py`
