
import os
import json
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# 1. Load dataset
df = pd.read_excel("placements_dataset.csv.xlsx")

df = df.loc[:, ~df.columns.astype(str).str.contains("^Unnamed")]

print("Dataset shape:", df.shape)
print("Columns:", df.columns.tolist())

# 2. Define target
target = "PlacedOrNot"

if target not in df.columns:
    raise ValueError(
        f"'{target}' not found. Check the printed column names."
    )

df = df.dropna(subset=[target]).copy()

X = df.drop(columns=[target])
y = pd.to_numeric(df[target], errors="raise").astype(int)

if set(y.unique()) != {0, 1}:
    raise ValueError("Target must contain 0 and 1 only.")

# 3. Identify feature types
numeric_features = X.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_features = X.select_dtypes(
    exclude=["number"]
).columns.tolist()

# 4. Preprocessing
numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features)
])

# 5. Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# 6. Create SVM pipeline
model = Pipeline([
    ("preprocessor", preprocessor),
    ("svm", SVC(
        kernel="rbf",
        C=1,
        gamma="scale"
    ))
])

# 7. Train
print("\nTraining SVM...")
model.fit(X_train, y_train)
print("Training completed!")

# 8. Predict
y_pred = model.predict(X_test)

# 9. Evaluate
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)

print("\nSVM RESULTS")
print("Accuracy:", round(accuracy * 100, 2), "%")
print("Precision:", round(precision * 100, 2), "%")
print("Recall:", round(recall * 100, 2), "%")
print("F1 Score:", round(f1 * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=["Not Placed", "Placed"],
    zero_division=0
))

# 10. Confusion matrix
cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

print("\nConfusion Matrix:")
print(cm)

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Not Placed", "Placed"],
    yticklabels=["Not Placed", "Placed"]
)

plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.title("Confusion Matrix - SVM Classifier")
plt.tight_layout()

plt.savefig(
    "confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# 11. Save model and metrics
os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/svm_pipeline.joblib")

metrics = {
    "accuracy": float(accuracy),
    "precision": float(precision),
    "recall": float(recall),
    "f1_score": float(f1),
    "confusion_matrix": cm.tolist(),
    "training_samples": len(X_train),
    "testing_samples": len(X_test)
}

with open("models/metrics.json", "w") as f:
    json.dump(metrics, f, indent=4)

print("\nModel saved in models/svm_pipeline.joblib")
print("Metrics saved in models/metrics.json")
print("Confusion matrix saved as confusion_matrix.png")
print("\nPROCESS COMPLETED!")
