import pandas as pd
import numpy as np
import pickle
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Realistic Loan Approval Dataset
np.random.seed(42)
n_samples = 300

income = np.random.uniform(25000, 250000, n_samples)          # Monthly Income
credit_score = np.random.uniform(300, 850, n_samples)         # CIBIL Score
loan_amount = np.random.uniform(100000, 5000000, n_samples)   # Loan Amount
existing_emi = np.random.uniform(0, 50000, n_samples)         # Existing EMIs
dependents = np.random.randint(0, 5, n_samples)

# Approval Logic Formula
dti_ratio = (existing_emi / income) * 100
score = (credit_score * 0.4) + ((2000000 / loan_amount) * 10) - (dti_ratio * 2)

# Binary Target: 1 = Approved, 0 = Rejected
status = np.where(score > 280, 1, 0)

df = pd.DataFrame({
    'income': income,
    'credit_score': credit_score,
    'loan_amount': loan_amount,
    'existing_emi': existing_emi,
    'dependents': dependents,
    'status': status
})

X = df[['income', 'credit_score', 'loan_amount', 'existing_emi', 'dependents']]
y = df['status']

model = Pipeline([
    ('scaler', StandardScaler()),
    ('classifier', GradientBoostingClassifier(random_state=42))
])

model.fit(X, y)

with open('loan_model.pkl', 'wb') as f:
    pickle.dump(model, f)

print("✅ Loan Approval ML Model trained & saved successfully!")