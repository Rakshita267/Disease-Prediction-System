from pathlib import Path
import json
import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
from preprocess import load_dataset, FEATURES, TARGET

ROOT = Path(__file__).resolve().parent
df = load_dataset(ROOT / "dataset" / "disease_dataset.csv")
X, y = df[FEATURES], df[TARGET]
numeric = [c for c in FEATURES if c != "Gender"]
categorical = ["Gender"]

preprocessor = ColumnTransformer([
    ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), numeric),
    ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                      ("onehot", OneHotEncoder(handle_unknown="ignore"))]), categorical)
])
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

candidates = {
    "Random Forest": RandomForestClassifier(n_estimators=180, random_state=42, class_weight="balanced"),
    "Decision Tree": DecisionTreeClassifier(max_depth=8, random_state=42, class_weight="balanced"),
    "Logistic Regression": LogisticRegression(max_iter=2000),
    "Naive Bayes": GaussianNB()
}
results = {}
best_name, best_score, best_pipeline = None, -1, None

for name, estimator in candidates.items():
    pipeline = Pipeline([("preprocessor", preprocessor), ("model", estimator)])
    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)
    score = accuracy_score(y_test, predictions)
    results[name] = {
        "accuracy": round(float(score), 4),
        "classification_report": classification_report(y_test, predictions, output_dict=True, zero_division=0)
    }
    if score > best_score:
        best_name, best_score, best_pipeline = name, score, pipeline

models_dir = ROOT / "models"
models_dir.mkdir(exist_ok=True)
joblib.dump(best_pipeline, models_dir / "disease_model.pkl")
predictions = best_pipeline.predict(X_test)
labels = sorted(y.unique())
cm = confusion_matrix(y_test, predictions, labels=labels)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
fig, ax = plt.subplots(figsize=(10, 7))
disp.plot(ax=ax, xticks_rotation=35, cmap="Blues", colorbar=False)
plt.tight_layout()
plt.savefig(models_dir / "confusion_matrix.png", dpi=150)
plt.close(fig)

summary = {
    "best_model": best_name,
    "best_accuracy": round(float(best_score), 4),
    "dataset_rows": int(len(df)),
    "note": "Metrics are from a synthetic educational dataset and have no clinical meaning.",
    "models": results
}
(models_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(f"Training complete. Best demo model: {best_name}")
print(f"Test accuracy on synthetic data: {best_score:.3f}")
print("Saved model and metrics in the models folder.")
