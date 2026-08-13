from flask import Flask, render_template, request
import pickle
import pandas as pd
import numpy as np

app = Flask(__name__)

with open('loan_model.pkl', 'rb') as f:
    model = pickle.load(f)

@app.route('/')
def home():
    return render_template('loan_index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.form
        
        income = float(data.get('income', 50000))
        credit_score = float(data.get('credit_score', 750))
        loan_amount = float(data.get('loan_amount', 500000))
        tenure_years = float(data.get('tenure_years', 5))
        existing_emi = float(data.get('existing_emi', 5000))
        dependents = int(data.get('dependents', 1))

        input_df = pd.DataFrame([{
            'income': income,
            'credit_score': credit_score,
            'loan_amount': loan_amount,
            'existing_emi': existing_emi,
            'dependents': dependents
        }])

        # Probability calculation
        prob = model.predict_proba(input_df)[0][1] * 100
        approval_prob = round(float(prob), 1)

        # Financial Metrics
        dti_ratio = round(((existing_emi) / income) * 100, 1)
        
        # Monthly Loan EMI Calculation (Assuming 9.5% interest)
        r = (9.5 / 12) / 100
        n = tenure_years * 12
        new_emi = round((loan_amount * r * ((1+r)**n)) / (((1+r)**n) - 1), 0)

        is_approved = approval_prob >= 55.0

        return render_template('loan_index.html',
                               submitted=True,
                               is_approved=is_approved,
                               approval_prob=approval_prob,
                               income=income,
                               credit_score=credit_score,
                               loan_amount=loan_amount,
                               tenure_years=tenure_years,
                               existing_emi=existing_emi,
                               new_emi=new_emi,
                               dti_ratio=dti_ratio,
                               dependents=dependents)

    except Exception as e:
        return render_template('loan_index.html', error=f"Error: {str(e)}")

if __name__ == '__main__':
    app.run(debug=True, port=5002)