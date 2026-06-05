import lightgbm as lgb
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

np.random.seed(42)
n_customers = 1000  # More data

data = {
    'age': np.random.randint(18, 70, n_customers),
    'balance': np.random.randint(0, 100000, n_customers),
    'transactions_per_month': np.random.randint(0, 20, n_customers),
    'credit_score': np.random.randint(300, 850, n_customers),
    'years_with_bank': np.random.randint(0, 20, n_customers),
}

df = pd.DataFrame(data)

# More realistic churn pattern
churn_score = (
    (df['transactions_per_month'] < 5) * 0.35 +
    (df['balance'] < 20000) * 0.30 +
    (df['credit_score'] < 600) * 0.25 +
    (df['years_with_bank'] < 2) * 0.10
)

df['left_bank'] = (np.random.random(n_customers) < churn_score).astype(int)

feature_cols = ['age', 'balance', 'transactions_per_month', 'credit_score', 'years_with_bank']
X = df[feature_cols]
y = df['left_bank']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# OPTIMIZED MODEL
model = lgb.LGBMClassifier(
    n_estimators=200,      # More trees
    max_depth=4,           # Limit depth
    learning_rate=0.05,    # Slower learning
    min_child_samples=20,  # Minimum data in leaf
    class_weight='balanced', # Handle imbalance
    random_state=42,
    verbose=-1
)

model.fit(X_train, y_train)
y_pred = model.predict(X_test)

print("\n" + "="*60)
print("OPTIMIZED LIGHTGBM MODEL")
print("="*60)
print(f"Dataset: {n_customers} customers, {df['left_bank'].sum()} leavers ({df['left_bank'].mean():.1%})")
print(f"Accuracy: {accuracy_score(y_test, y_pred):.1%}")
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['Stayed', 'Left']))

# Feature importance with visualization
importance_df = pd.DataFrame({
    'Feature': feature_cols,
    'Importance': model.feature_importances_
}).sort_values('Importance', ascending=False)

print("\n" + "="*60)
print("FEATURE IMPORTANCE")
print("="*60)
for i, row in importance_df.iterrows():
    bar = "█" * (row['Importance'] // 10)
    print(f"{row['Feature']:25s} : {row['Importance']:3d} {bar}")

# Risk scoring function
print("\n" + "="*60)
print("RISK ASSESSMENT TOOL")
print("="*60)

def assess_risk(age, balance, transactions, credit_score, years):
    customer = pd.DataFrame([{
        'age': age,
        'balance': balance,
        'transactions_per_month': transactions,
        'credit_score': credit_score,
        'years_with_bank': years
    }])
    risk = model.predict_proba(customer)[0][1]
    
    if risk < 0.3:
        level = "🟢 LOW RISK"
    elif risk < 0.6:
        level = "🟡 MEDIUM RISK"
    else:
        level = "🔴 HIGH RISK"
    
    return risk, level

# Test different profiles
test_cases = [
    (35, 75000, 12, 720, 5, "Wealthy, active professional"),
    (25, 3000, 2, 520, 1, "Student, low activity"),
    (50, 45000, 6, 680, 10, "Stable long-term customer"),
    (28, 1000, 0, 450, 0, "High-risk new customer"),
]

print("\nCustomer Risk Assessment:")
for age, bal, trans, credit, years, desc in test_cases:
    risk, level = assess_risk(age, bal, trans, credit, years)
    print(f"\n{desc}:")
    print(f"  Risk: {risk:.1%} - {level}")

print("\n" + "="*60)
print("BUSINESS RECOMMENDATIONS:")
print("="*60)
top_features = importance_df['Feature'].head(2).tolist()
print(f"✅ Focus retention efforts on customers with low {top_features[0]} and low {top_features[1]}")
print("✅ Offer incentives to customers with <5 transactions/month")
print("✅ Target credit building programs for low credit scores")

input("\nPress Enter to exit...")