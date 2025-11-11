import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# Load data
df = pd.read_csv("D:\\customer_churn classifier\\customer_churn.csv")

# Remove duplicates
df_cleaned = df.drop_duplicates()

# Handle missing values
numeric_cols = ['Age', 'Tenure', 'Usage Frequency', 'Support Calls', 'Payment Delay', 'Total Spend', 'Last Interaction']
for col in numeric_cols:
    df_cleaned[col] = df_cleaned[col].fillna(df_cleaned[col].mean())

categorical_cols = ['Churn', 'Gender', 'Subscription Type', 'Contract Length']
for col in categorical_cols:
    df_cleaned[col] = df_cleaned[col].fillna(df_cleaned[col].mode()[0])

# Encode categorical columns (except target)
cat_features = ['Gender', 'Subscription Type', 'Contract Length']
label_encoders = {}
for col in cat_features:
    le = LabelEncoder()
    df_cleaned[col] = le.fit_transform(df_cleaned[col])
    label_encoders[col] = le

# Encode target column
if df_cleaned['Churn'].dtype == 'object':
    le_churn = LabelEncoder()
    df_cleaned['Churn'] = le_churn.fit_transform(df_cleaned['Churn'])

# Drop CustomerID as it's not useful for modeling
df_cleaned = df_cleaned.drop('CustomerID', axis=1)

# Split features and target
X = df_cleaned.drop('Churn', axis=1)
y = df_cleaned['Churn']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Feature scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Train multiple models
models = {
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "Logistic Regression": LogisticRegression(max_iter=500, random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, random_state=42)
}

results = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    results[name] = acc
    print(f"\n{name} Results:")
    print("Accuracy:", round(acc, 4))
    print(classification_report(y_test, y_pred))

# Compare model accuracy
print("\nModel Comparison:")
for name, acc in results.items():
    print(f"{name}: {round(acc*100, 2)}%")