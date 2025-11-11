# depression_prediction.py
import pandas as pd
import numpy as np
import re
import string
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score, roc_curve
)
from sklearn.pipeline import Pipeline
import joblib

# ==========================
# 1. Load dataset
# ==========================
df = pd.read_csv("reddit_depression_sample_50000.csv")

print("Dataset shape:", df.shape)
print("Columns:", df.columns)

# ==========================
# 2. Preprocess text
# ==========================
def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"http\S+", "", text)   # remove URLs
    text = re.sub(r"@\w+", "", text)      # remove mentions
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text).strip()
    return text

df["clean_text"] = df["title"].astype(str).apply(clean_text)

# Map label: depression/suicide → 1, others → 0
df["label"] = df["subreddit"].apply(
    lambda x: 1 if isinstance(x, str) and ("depress" in x.lower() or "suicide" in x.lower()) else 0
)

print("Class balance:\n", df["label"].value_counts())

# ==========================
# 3. Train-test split
# ==========================
X_train, X_test, y_train, y_test = train_test_split(
    df["clean_text"], df["label"],
    test_size=0.2, stratify=df["label"], random_state=42
)

# ==========================
# 4. Vectorizer
# ==========================
vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))

# ==========================
# 5. Models
# ==========================
models = {
    "LogisticRegression": LogisticRegression(
        max_iter=1000, solver="saga", class_weight="balanced", random_state=42
    ),
    "KNN": KNeighborsClassifier(n_neighbors=3),
    "SVM": SVC(kernel="linear", probability=True, class_weight="balanced", random_state=42)
}

results = []
roc_curves = {}

for name, model in models.items():
    print(f"\n===== Training {name} =====")
    pipeline = Pipeline([
        ("tfidf", vectorizer),
        ("clf", model)
    ])
    
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1] if hasattr(pipeline, "predict_proba") else pipeline.decision_function(X_test)
    
    # Metrics
    report = classification_report(y_test, y_pred, output_dict=True)
    cm = confusion_matrix(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_proba)
    
    print(classification_report(y_test, y_pred))
    print("Confusion matrix:\n", cm)
    print("ROC AUC:", roc_auc)
    
    results.append({
        "model": name,
        "accuracy": report["accuracy"],
        "precision": report["1"]["precision"],
        "recall": report["1"]["recall"],
        "f1": report["1"]["f1-score"],
        "roc_auc": roc_auc
    })
    
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    roc_curves[name] = (fpr, tpr, roc_auc)
    
    # Save trained model
    joblib.dump(pipeline, f"{name}_pipeline.joblib")

# ==========================
# 6. Results table
# ==========================
results_df = pd.DataFrame(results)
print("\n=== Comparison Table ===")
print(results_df)

results_df.to_csv("model_comparison_results.csv", index=False)

# ==========================
# 7. Bar chart comparison
# ==========================
plt.figure(figsize=(8, 6))
results_df.set_index("model")[["accuracy", "precision", "recall", "f1"]].plot(kind="bar")
plt.title("Model Performance Comparison")
plt.ylabel("Score")
plt.ylim(0, 1)
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("model_metrics_comparison.png")
plt.show()

# ==========================
# 8. ROC curves
# ==========================
plt.figure(figsize=(8, 6))
for name, (fpr, tpr, auc) in roc_curves.items():
    plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
plt.plot([0, 1], [0, 1], "k--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curves")
plt.legend()
plt.tight_layout()
plt.savefig("roc_curves.png")
plt.show()
