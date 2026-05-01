import pandas as pd
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib


# Safe path
file_path = os.path.join("data", "WA_Fn-UseC_-Telco-Customer-Churn.csv")

# Check file exists
if not os.path.exists(file_path):
    print("❌ Dataset not found. Please place CSV inside /data folder.")
    exit()

# Load data
df = pd.read_csv(file_path)

# Preprocessing
df.drop("customerID", axis=1, inplace=True)

df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors='coerce')
df.fillna(0, inplace=True)

# Encode categorical
# Convert target column
df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

# Convert all categorical columns to numeric
df = pd.get_dummies(df)

# Split
X = df.drop("Churn", axis=1)
y = df["Churn"]
# Save feature columns
import joblib
joblib.dump(X.columns.tolist(), "models/columns.pkl")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Model
model = RandomForestClassifier(n_estimators=200)
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)

print("✅ Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

# Save model
os.makedirs("models", exist_ok=True)
joblib.dump(model, "models/churn_model.pkl")

print("✅ Model saved in models/")