# Credit Card Fraud Detection

A beginner-friendly, full-stack **Credit Card Fraud Detection** web application built with **Python Flask**, **Scikit-learn**, **SQLite**, **Bootstrap 5**, and **Chart.js**. Users can log in, test new transactions using a real trained Machine Learning model, inspect risk levels (`Low`, `Medium`, `High`), manage fraud alerts, search transaction history, and download CSV reports.

---

## Key Features

1. **Authentication & User Roles (Login / Registration / Password Reset)**
   - Passwords hashed with `werkzeug.security`; session-based login (HttpOnly, SameSite=Lax cookie). Every request checks that the account still exists.
   - **Roles:** the seeded demo account (`admin@fraudguard.local` / `Admin@123`) is the **Administrator**. Self-registered users are **Fraud Analysts**: they can predict, upload CSVs, review alerts and export reports, but cannot open *Dataset & Email Settings* (dataset upload, retraining, SMTP config).
   - **Forgot Password** emails a signed reset link that expires after 30 minutes and works once. The page never reveals whether an email is registered. If SMTP is not configured and the app runs in debug mode, the link is shown on screen for local testing.
   - To make another user an administrator:
     `python -c "import sqlite3; c=sqlite3.connect('database/fraud_detection.db'); c.execute(\"UPDATE users SET is_admin=1, role='Administrator' WHERE email='user@example.com'\"); c.commit()"`
2. **Dashboard**
   - Total, Genuine, and Fraudulent transaction KPIs, fraud detection percentage, daily statistics bar chart, prediction breakdown doughnut chart, and recent transactions table.
   - Automatic Fraud Alert Notification banner when suspicious transactions are pending review.
3. **New Transaction Prediction**
   - Input Transaction ID, Amount, Time, and PCA features (`V1`–`V28`) or load 1-click Genuine, Medium Risk, and Fraudulent sample presets.
   - Real-time ML prediction with **Genuine / Fraudulent** result, **Risk Percentage / Model Confidence**, **Low / Medium / High Risk Indicator**, and **Transaction Summary**.
4. **Transaction History**
   - View all saved predictions with search by Transaction ID and filters by date range, amount range, prediction status, and risk level.
   - Inspect full feature vectors in a detail modal.
5. **Fraud Alerts**
   - Dedicated queue of suspicious transactions with risk level, alert status (`Pending Review` / `Reviewed`), and a **Mark as Reviewed** workflow with optional analyst notes.
6. **Reports, CSV & PDF Export**
   - Total, Fraud, and Genuine transaction reports, interactive charts, ML model evaluation metrics (**Precision, Recall, F1-Score, ROC-AUC, and Confusion Matrix**), and one-click CSV downloads.
   - **PDF report generation** (ReportLab): Total / Fraud / Genuine reports from the Reports page, or a PDF of the current filters from Transaction History. Each report includes an executive summary, model evaluation, and the transaction table.
7. **Actual Dataset Integration**
   - Trains on the real Kaggle *Credit Card Fraud Detection* dataset (284,807 transactions). It is picked up automatically from, in order: the `DATASET_PATH` environment variable, `data/creditcard.csv`, or `Cridit_Card_Fraud_Detection/DATASET.csv`. If none exists, the generated sample data is used.
   - **Dataset & Email Settings** page: shows the active dataset and model metrics, uploads a new dataset, and retrains with one click.
8. **CSV Transaction Upload (Batch Prediction)**
   - On **New Transaction**, upload a CSV (`Time, V1–V28, Amount`, optional `transaction_id`) of up to 2,000 rows. Every row is validated, scored, and saved; suspicious rows go to Fraud Alerts. A sample CSV can be downloaded from the page.
9. **Explainable AI (SHAP)**
   - Every prediction shows the top features that pushed it towards *Fraud* or *Genuine*, computed with SHAP `TreeExplainer` (Random Forest) or `LinearExplainer` (Logistic Regression), plus a plain-language summary. Also shown in each transaction's **Details** modal.
10. **Admin Email Fraud Notification**
    - When a transaction is predicted *Fraudulent*, an HTML alert email (including the SHAP summary) is sent to the admin address; a CSV batch sends one summary email. Configure SMTP on the **Dataset & Email Settings** page and verify with **Send Test Email**. Without SMTP credentials, alerts are recorded in the Email Notification Log as *Simulated*.

---

## Project Structure

```text
Credit-Card-Fraud-Detection-Using-Machine-Learning/
├── app.py                        # Main Flask application entry point
├── config.py                     # Configuration paths and risk thresholds
├── requirements.txt              # Python package dependencies
├── README.md                     # Documentation and setup instructions
├── backend/
│   ├── __init__.py
│   ├── auth.py                   # Login, Register, Forgot Password, Logout routes
│   ├── routes.py                 # Page routes and REST API endpoints
│   ├── ml_service.py             # ML pipeline, batch predictions & SHAP explanations
│   ├── email_service.py          # Admin fraud alert emails (SMTP) & email log
│   └── pdf_service.py            # PDF report generation (ReportLab)
├── database/
│   ├── __init__.py
│   └── db.py                     # SQLite schema initialization & sample seed data
├── ml/
│   ├── __init__.py
│   ├── generate_sample_data.py   # Generates Kaggle-schema sample data if needed
│   ├── train_model.py            # Cleans, balances, trains, evaluates & saves model
│   ├── fraud_model.joblib        # Saved scikit-learn Pipeline (generated)
│   └── model_metrics.json        # Saved evaluation metrics (generated)
├── data/
│   ├── sample_creditcard.csv     # Realistic Kaggle-schema sample dataset
│   └── sample_test_cases.json    # Verified Low, Medium & High risk UI test cases
├── templates/
│   ├── base.html                 # Shared sidebar, topbar & modal layout
│   ├── login.html                # Login / Registration / Forgot Password page
│   ├── dashboard.html            # Dashboard overview & charts
│   ├── new_transaction.html      # New Transaction prediction form & result
│   ├── history.html              # Searchable/filterable Transaction History
│   ├── alerts.html               # Fraud Alerts queue & review workflow
│   ├── reports.html              # Reports, model metrics, CSV & PDF export
│   └── settings.html             # Dataset integration & admin email settings
└── static/
    ├── css/
    │   └── style.css             # White & light-blue theme with dark navy text
    └── js/
        ├── main.js               # Shared UI helpers, badges & detail modal
        ├── dashboard.js          # Dashboard KPI & chart rendering
        ├── predict.js            # Form validation, presets & prediction API
        ├── history.js            # History search/filtering & CSV export
        ├── alerts.js             # Alert queue & Mark as Reviewed logic
        ├── reports.js            # Report charts, metrics & summary tables
        └── settings.js           # Dataset upload/retrain & email settings
```

---

## Machine Learning Workflow (`ml/train_model.py`)

1. **Load Dataset**: Loads the real Kaggle Credit Card Fraud Detection dataset if present (`DATASET_PATH` env var, `data/creditcard.csv`, or `Cridit_Card_Fraud_Detection/DATASET.csv`); otherwise automatically generates `data/sample_creditcard.csv` matching the exact Kaggle schema (`Time`, `V1`–`V28`, `Amount`, `Class`).
2. **Clean & Preprocess**: Drops missing values and duplicates, enforces numeric schema, and applies `StandardScaler` inside a Scikit-learn `Pipeline`.
3. **Stratified Split**: Splits 80% training / 20% testing while preserving fraud ratio.
4. **Handle Class Imbalance**: Applies minority-class oversampling with subtle Gaussian jitter on the **training split only** (preventing test data leakage), combined with `class_weight="balanced"`.
5. **Train & Compare Models**: Trains both **Random Forest** and **Logistic Regression**.
6. **Evaluate & Save**: Computes Precision, Recall, F1-score, ROC-AUC, and Confusion Matrix on the untouched test set, saves the best pipeline to `ml/fraud_model.joblib`, and writes metrics to `ml/model_metrics.json`.

> **Using the Real Kaggle Dataset:** The bundled `Cridit_Card_Fraud_Detection/DATASET.csv` is used automatically. To use another copy, upload it on the **Dataset & Email Settings** page, or place it at `data/creditcard.csv` and run `python ml/train_model.py`. Training on the full dataset takes about a minute.
>
> Results on the real dataset (held-out 20% test set, 56,746 transactions): Random Forest with Precision 69.7%, Recall 80.0%, F1 74.5%, ROC-AUC 98.1%.

### Admin Email Setup (Gmail example)

1. Turn on 2-Step Verification for the sending Google account and create an **App Password**.
2. Open **Dataset & Email Settings**, set Admin Email (recipient), SMTP host `smtp.gmail.com`, port `587`, STARTTLS on, SMTP username = sending Gmail address, password = the App Password.
3. Click **Save Settings**, then **Send Test Email**.

SMTP defaults can also come from environment variables: `ADMIN_ALERT_EMAIL`, `SMTP_HOST`, `SMTP_PORT`, `SMTP_USER`, `SMTP_PASSWORD`, `SMTP_USE_TLS`.

---

## How to Run in VS Code (Windows PowerShell)

1. **Open the project folder in VS Code**:
   - Click `File` -> `Open Folder...` and select `Credit-Card-Fraud-Detection-Using-Machine-Learning`.
   - Open the integrated terminal in VS Code (`Ctrl + ~`) and ensure it is using **PowerShell**.

2. **Create and activate a virtual environment**:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
   *(If PowerShell blocks script execution, run `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned` once and re-run the activate command.)*

3. **Install dependencies**:
   ```powershell
   pip install -r requirements.txt
   ```

4. **Train the Machine Learning model** *(optional if `ml/fraud_model.joblib` already exists)*:
   ```powershell
   python ml/train_model.py
   ```

5. **Run the Flask web application**:
   ```powershell
   python app.py
   ```

6. **Open in your browser**:
   - Go to [http://127.0.0.1:5000](http://127.0.0.1:5000)
   - Click **Fill Demo Credentials** or sign in with:
     - **Email:** `admin@fraudguard.local`
     - **Password:** `Admin@123`
   - Or click the **Register** tab to create your own account.

---

## Application Flow

`User Login` -> `Dashboard` -> `New Transaction (Enter Details & Click Predict)` -> `ML Model Prediction & Risk Level` -> `Saved to SQLite Database` -> `Transaction History` -> `Fraud Alerts (Mark as Reviewed)` -> `Reports & CSV / PDF Export`

Batch path: `New Transaction -> Upload CSV` -> `Batch ML Predictions` -> `Admin Email for Fraud Rows` -> `Fraud Alerts`

 <!-- Demo Account (Ready to Use)
Email: admin@fraudguard.local
Password: Admin@123 -->
