from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import pandas as pd
import os
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE_DIR, 'loan_approval_dataset (1).csv')

app = Flask(__name__)
CORS(app)


def load_and_train(csv_path=CSV_PATH):
    df = pd.read_csv(csv_path)
    # normalize column names (strip whitespace)
    df.columns = df.columns.str.strip()

    # map categorical columns
    # loan_status -> target
    if 'loan_status' in df.columns:
        df['loan_status'] = df['loan_status'].str.strip()
        status_map = {'Approved': 1, 'Rejected': 0}
        df['target'] = df['loan_status'].map(status_map)
        # remove the original string column so downstream features are numeric
        df = df.drop(columns=['loan_status'])
    else:
        raise RuntimeError('Expected column loan_status in CSV')

    # map education/self_employed
    if 'education' in df.columns:
        df['education'] = df['education'].str.strip()
        education_map = {'Graduate': 1, 'Not Graduate': 0}
        df['education'] = df['education'].map(education_map).fillna(0).astype(int)

    if 'self_employed' in df.columns:
        df['self_employed'] = df['self_employed'].str.strip()
        self_map = {'Yes': 1, 'No': 0}
        df['self_employed'] = df['self_employed'].map(self_map).fillna(0).astype(int)

    # drop id-like column if present
    if 'loan_id' in df.columns:
        df = df.drop(columns=['loan_id'])

    # Features to scale
    scale_list = [
        'no_of_dependents', 'income_annum', 'loan_amount', 'loan_term', 'cibil_score',
        'residential_assets_value', 'commercial_assets_value', 'luxury_assets_value', 'bank_asset_value'
    ]

    # Ensure columns exist and convert types
    for col in scale_list:
        if col not in df.columns:
            raise RuntimeError(f'Missing expected column: {col}')
        df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0.0)

    # Prepare X and y
    X = df.drop(columns=['target'])
    y = df['target'].astype(int)

    scaler = StandardScaler()
    X_scaled_part = scaler.fit_transform(X[scale_list])
    X_scaled = X.copy()
    X_scaled[scale_list] = X_scaled_part

    # Train a simple, fast model (Logistic Regression)
    model = LogisticRegression(max_iter=1000)
    model.fit(X_scaled, y)

    # Return objects needed for prediction
    return {
        'model': model,
        'scaler': scaler,
        'scale_list': scale_list,
        'feature_columns': X.columns.tolist()
    }


artifacts = load_and_train()


def preprocess_input(data, artifacts):
    # build single-row DataFrame with same columns as training
    cols = artifacts['feature_columns']
    row = {c: 0 for c in cols}

    # copy categorical
    # expected keys from frontend: no_of_dependents, education, self_employed, income_annum, loan_amount, loan_term, cibil_score,
    # residential_assets_value, commercial_assets_value, luxury_assets_value, bank_asset_value
    mapping = {
        'no_of_dependents': int,
        'education': str,
        'self_employed': str,
        'income_annum': float,
        'loan_amount': float,
        'loan_term': int,
        'cibil_score': int,
        'residential_assets_value': float,
        'commercial_assets_value': float,
        'luxury_assets_value': float,
        'bank_asset_value': float
    }

    # apply values if present
    for k, t in mapping.items():
        if k in data:
            val = data[k]
            if k in ['education', 'self_employed']:
                s = str(val).strip()
                if k == 'education':
                    row['education'] = 1 if s == 'Graduate' else 0
                else:
                    row['self_employed'] = 1 if s == 'Yes' else 0
            else:
                try:
                    row[k] = float(val)
                except Exception:
                    row[k] = 0.0

    # convert to DataFrame and scale numeric columns
    df_row = pd.DataFrame([row])
    # scale numeric columns
    scaler = artifacts['scaler']
    scale_list = artifacts['scale_list']
    df_row[scale_list] = scaler.transform(df_row[scale_list])

    # ensure column order
    df_row = df_row[artifacts['feature_columns']]
    return df_row


@app.route('/')
def index():
    # serve the local index.html so you can open http://localhost:5000
    return send_from_directory(BASE_DIR, 'index.html')


@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    if not data:
        return jsonify({'error': 'Invalid JSON body'}), 400

    try:
        row = preprocess_input(data, artifacts)
        model = artifacts['model']
        prob = None
        if hasattr(model, 'predict_proba'):
            proba = model.predict_proba(row)[0][1]
            prob = float(proba)
        pred = model.predict(row)[0]
        label = 'Approved' if int(pred) == 1 else 'Rejected'
        return jsonify({'prediction': label, 'probability': prob})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    # Run on all interfaces so you can test from the same machine
    app.run(host='0.0.0.0', port=5000, debug=True)
