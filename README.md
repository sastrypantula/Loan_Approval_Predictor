# Loan Approval Prediction — Local Integration

This project contains a static frontend (`index.html`), a CSV dataset (`loan_approval_dataset (1).csv`) and a small backend (`app.py`) that trains a simple model on the dataset and exposes a `/predict` endpoint used by the frontend.

Quick start (Windows PowerShell):

1. Create and activate a virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2. Install dependencies

```powershell
pip install -r requirements.txt
```

3. Run the server

```powershell
python app.py
```

4. Open the app in your browser

Navigate to: http://localhost:5000

Notes
- The server trains a Logistic Regression model on startup using `loan_approval_dataset (1).csv`. Training is lightweight but may take a few seconds.
- The frontend POSTs to `/predict` with the same field names used in the form. The server returns `{ prediction: 'Approved' | 'Rejected', probability: 0.xx }`.
- If you prefer to serve the frontend separately, keep in mind CORS. The Flask app already enables CORS, but serving files from `file://` and calling `http://localhost:5000` may still be blocked by browser policies — use the provided Flask route for convenience.

If you want, I can also:
- Persist the trained model to disk with `joblib` so startup is faster.
- Replace/expand the model (RandomForest/XGBoost) or add unit tests.
