# =========================
# STEP 0 — INSTALL PACKAGES
# =========================
import subprocess, sys

subprocess.run([sys.executable, "-m", "pip", "install",
                "pandas", "numpy", "scikit-learn",
                "matplotlib", "seaborn", "-q"])

print("Packages installed successfully!")

# =========================
# STEP 1 — IMPORT LIBRARIES
# =========================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import mutual_info_classif
from sklearn.decomposition import PCA

import warnings
warnings.filterwarnings("ignore")

plt.rcParams['figure.figsize'] = (10, 5)
sns.set_style("whitegrid")

print("Libraries loaded!")

# =========================
# STEP 2 — LOAD DATASET
# =========================
column_names = [
    'age','sex','cp','trestbps','chol','fbs','restecg',
    'thalach','exang','oldpeak','slope','ca','thal','target'
]

url = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data"

df = pd.read_csv(url, header=None, names=column_names, na_values='?')

# clean data
df['target'] = df['target'].apply(lambda x: 1 if x > 0 else 0)
df.dropna(inplace=True)
df.reset_index(drop=True, inplace=True)

print("Dataset shape:", df.shape)
print(df.head())

# =========================
# STEP 3 — SPLIT FEATURES & TARGET
# =========================
X = df.drop('target', axis=1)
y = df['target']

# =========================
# STEP 4 — FEATURE SELECTION (Mutual Information)
# =========================
mi_scores = mutual_info_classif(X, y)
mi_series = pd.Series(mi_scores, index=X.columns).sort_values(ascending=False)

top_features = mi_series.head(7).index.tolist()
print("\nTop Features:", top_features)

X = X[top_features]

# =========================
# STEP 5 — TRAIN TEST SPLIT
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.3,
    random_state=42,
    stratify=y
)

# =========================
# STEP 6 — TRAIN FULL TREE
# =========================
full_tree = DecisionTreeClassifier(criterion='entropy', random_state=42)
full_tree.fit(X_train, y_train)

y_pred_full = full_tree.predict(X_test)

print("\nFULL TREE ACCURACY:", accuracy_score(y_test, y_pred_full))

# =========================
# STEP 7 — PRUNING (LIMIT DEPTH)
# =========================
depth_accuracies = []

for d in range(1, 15):
    model = DecisionTreeClassifier(criterion='entropy', max_depth=d, random_state=42)
    model.fit(X_train, y_train)
    acc = accuracy_score(y_test, model.predict(X_test))
    depth_accuracies.append(acc)

best_depth = np.argmax(depth_accuracies) + 1
print("\nBest Depth Found:", best_depth)

# =========================
# STEP 8 — FINAL PRUNED MODEL
# =========================
pruned_tree = DecisionTreeClassifier(
    criterion='entropy',
    max_depth=best_depth,
    min_samples_split=8,
    min_samples_leaf=4,
    random_state=42
)

pruned_tree.fit(X_train, y_train)

y_pred = pruned_tree.predict(X_test)

print("\nPRUNED MODEL ACCURACY:", accuracy_score(y_test, y_pred))

# =========================
# STEP 9 — CONFUSION MATRIX
# =========================
cm = confusion_matrix(y_test, y_pred)

sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.savefig("decision_tree.png")
plt.show(block=False)
plt.close()

# =========================
# STEP 10 — CLASSIFICATION REPORT
# =========================
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

# =========================
# STEP 11 — VISUALIZE TREE
# =========================
plt.figure(figsize=(20,10))
plot_tree(pruned_tree,
          feature_names=top_features,
          class_names=["No Disease", "Disease"],
          filled=True)
plt.show()

# =========================
# STEP 12 — PREDICT NEW PATIENT
# =========================
new_patient = pd.DataFrame([[
    63, 145, 233, 150, 2.3, 0, 1
]], columns=top_features)

prediction = pruned_tree.predict(new_patient)
prob = pruned_tree.predict_proba(new_patient)

print("\nNew Patient Prediction:", "Heart Disease" if prediction[0]==1 else "No Disease")
print("Confidence:", prob)