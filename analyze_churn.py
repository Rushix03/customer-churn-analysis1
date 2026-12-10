from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "telecom_customer_churn_7043.csv"
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

df = pd.read_csv(DATA)
print("Shape:", df.shape)
print("\\nMissing values:\\n", df.isna().sum().sort_values(ascending=False).head())
print("\\nDuplicate rows:", df.duplicated().sum())
df = df.drop_duplicates().copy()

# Exploratory analysis
churn_rate = (df["Churn"].eq("Yes").mean() * 100)
print(f"\\nDemo-data churn rate: {churn_rate:.1f}%")

plt.figure(figsize=(6, 4))
df["Churn"].value_counts().reindex(["No", "Yes"]).plot(kind="bar")
plt.title("Customer Churn Distribution (Synthetic Demo Data)")
plt.xlabel("Churn")
plt.ylabel("Customer count")
plt.tight_layout()
plt.savefig(OUT / "churn_distribution.png", dpi=150)
plt.close()

plt.figure(figsize=(8, 5))
pd.crosstab(df["Contract"], df["Churn"])[["No", "Yes"]].plot(kind="bar")
plt.title("Churn by Contract Type")
plt.xlabel("Contract")
plt.ylabel("Customer count")
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig(OUT / "churn_by_contract.png", dpi=150)
plt.close()

plt.figure(figsize=(8, 5))
df.boxplot(column="tenure", by="Churn")
plt.title("Tenure Distribution by Churn")
plt.suptitle("")
plt.xlabel("Churn")
plt.tight_layout()
plt.savefig(OUT / "tenure_by_churn.png", dpi=150)
plt.close()

# Modeling: exclude customer identifier and target from features.
X = df.drop(columns=["Churn", "customerID"])
y = df["Churn"].map({"No": 0, "Yes": 1})
categorical = X.select_dtypes(include=["object"]).columns.tolist()
numeric = X.select_dtypes(exclude=["object"]).columns.tolist()

numeric_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])
categorical_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])
preprocess = ColumnTransformer([
    ("num", numeric_pipe, numeric),
    ("cat", categorical_pipe, categorical)
])
model = Pipeline([
    ("preprocess", preprocess),
    ("classifier", LogisticRegression(max_iter=1500, class_weight="balanced"))
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
model.fit(X_train, y_train)
pred = model.predict(X_test)

accuracy = accuracy_score(y_test, pred)
print(f"\\nTest accuracy: {accuracy:.3f}")
print("\\nClassification report:\\n", classification_report(y_test, pred, target_names=["No churn", "Churn"]))

cm = confusion_matrix(y_test, pred)
plt.figure(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Predicted no", "Predicted churn"],
            yticklabels=["Actual no", "Actual churn"])
plt.title("Confusion Matrix")
plt.tight_layout()
plt.savefig(OUT / "confusion_matrix.png", dpi=150)
plt.close()

(OUT / "model_metrics.txt").write_text(
    f"Test accuracy: {accuracy:.4f}\\n\\n" +
    classification_report(y_test, pred, target_names=["No churn", "Churn"]),
    encoding="utf-8"
)
print(f"\\nSaved charts and metrics to: {OUT}")
