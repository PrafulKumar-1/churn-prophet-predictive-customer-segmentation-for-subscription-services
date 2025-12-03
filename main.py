import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve

# Generate synthetic customer data
np.random.seed(42)
n_samples = 1000

data = {
    'CustomerID': range(1, n_samples + 1),
    'Age': np.random.randint(18, 65, n_samples),
    'SubscriptionLengthMonths': np.random.randint(1, 24, n_samples),
    'MonthlyBill': np.random.uniform(20, 100, n_samples),
    'TotalUsageGB': np.random.randint(50, 500, n_samples),
    'SupportTickets': np.random.randint(0, 5, n_samples),
    'PaymentMethod': np.random.choice(['Credit Card', 'PayPal', 'Bank Transfer'], n_samples),
    'Churn': np.random.choice([0, 1], n_samples, p=[0.8, 0.2]) # 20% churn rate
}

df = pd.DataFrame(data)

# Preprocessing
le = LabelEncoder()
df['PaymentMethod'] = le.fit_transform(df['PaymentMethod'])

X = df.drop(['CustomerID', 'Churn'], axis=1)
y = df['Churn']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Model Training (Logistic Regression)
model = LogisticRegression(random_state=42)
model.fit(X_train, y_train)

# Predictions and Evaluation
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

print("Classification Report (Logistic Regression):\n", classification_report(y_test, y_pred))
print("Confusion Matrix (Logistic Regression):\n", confusion_matrix(y_test, y_pred))
print("AUC-ROC (Logistic Regression):", roc_auc_score(y_test, y_prob))

# Visualize ROC Curve
fpr, tpr, thresholds = roc_curve(y_test, y_prob)
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, label=f'AUC = {roc_auc_score(y_test, y_prob):.2f}')
plt.plot([0, 1], [0, 1], 'k--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve')
plt.legend()
plt.show()

# Model Training (Random Forest)
rf_model = RandomForestClassifier(random_state=42)
rf_model.fit(X_train, y_train)

# Predictions and Evaluation (Random Forest)
rf_y_pred = rf_model.predict(X_test)
rf_y_prob = rf_model.predict_proba(X_test)[:, 1]

print("\nClassification Report (Random Forest):\n", classification_report(y_test, rf_y_pred))
print("Confusion Matrix (Random Forest):\n", confusion_matrix(y_test, rf_y_pred))
print("AUC-ROC (Random Forest):", roc_auc_score(y_test, rf_y_prob))

# Visualize Feature Importance (Random Forest)
feature_importances = rf_model.feature_importances_
feature_names = X.columns
importance_df = pd.DataFrame({'Feature': feature_names, 'Importance': feature_importances})
importance_df = importance_df.sort_values('Importance', ascending=False)

plt.figure(figsize=(10, 6))
sns.barplot(x='Importance', y='Feature', data=importance_df)
plt.title('Feature Importance (Random Forest)')
plt.show()

# Model Training (Gradient Boosting)
gb_model = GradientBoostingClassifier(random_state=42)
gb_model.fit(X_train, y_train)

# Predictions and Evaluation (Gradient Boosting)
gb_y_pred = gb_model.predict(X_test)
gb_y_prob = gb_model.predict_proba(X_test)[:, 1]

print("\nClassification Report (Gradient Boosting):\n", classification_report(y_test, gb_y_pred))
print("Confusion Matrix (Gradient Boosting):\n", confusion_matrix(y_test, gb_y_pred))
print("AUC-ROC (Gradient Boosting):", roc_auc_score(y_test, gb_y_prob))