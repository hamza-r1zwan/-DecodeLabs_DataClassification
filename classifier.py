# ============================================================
# DecodeLabs AI Internship - Batch 2026
# Project 2: Data Classification Using AI
# Algorithm: K-Nearest Neighbors (KNN)
# Dataset: Iris Benchmark
# ============================================================

# --- STEP 1: IMPORT LIBRARIES ---
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    accuracy_score
)

print("=" * 50)
print("   DecodeLabs Project 2: Data Classification")
print("=" * 50)

# --- STEP 2: LOAD THE DATASET ---
iris = load_iris()
X = iris.data        # Features: sepal length, sepal width, petal length, petal width
y = iris.target      # Labels: 0=Setosa, 1=Versicolor, 2=Virginica

# View it as a DataFrame
df = pd.DataFrame(X, columns=iris.feature_names)
df['species'] = [iris.target_names[i] for i in y]

print("\n[1] Dataset Loaded Successfully!")
print(f"    Shape: {df.shape}")
print(f"    Classes: {list(iris.target_names)}")
print(f"    Features: {list(iris.feature_names)}")
print("\n    First 5 rows:")
print(df.head())

# --- STEP 3: FEATURE SCALING (The Gatekeeper Rule) ---
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("\n[2] Feature Scaling Applied (Mean=0, Variance=1)")

# --- STEP 4: TRAIN-TEST SPLIT (80/20 with shuffle) ---
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y,
    test_size=0.2,       # 20% test
    random_state=42,     # reproducibility
    shuffle=True         # remove order bias
)

print(f"\n[3] Data Split Complete!")
print(f"    Training samples : {len(X_train)}")
print(f"    Testing samples  : {len(X_test)}")

# --- STEP 5: FIND OPTIMAL K (Elbow Method) ---
print("\n[4] Finding Optimal K...")
error_rates = []
k_range = range(1, 21)

for k in k_range:
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train, y_train)
    preds = knn.predict(X_test)
    error_rates.append(1 - accuracy_score(y_test, preds))

# Plot elbow curve
plt.figure(figsize=(10, 5))
plt.plot(k_range, error_rates, marker='o', color='navy', linestyle='--')
plt.title('Elbow Method: Error Rate vs K Value')
plt.xlabel('K Value')
plt.ylabel('Error Rate')
plt.xticks(k_range)
plt.grid(True)
plt.tight_layout()
plt.savefig('elbow_curve.png')
plt.show()
print("    Elbow curve saved as elbow_curve.png")

# Pick the best K
best_k = k_range[error_rates.index(min(error_rates))]
print(f"    Optimal K = {best_k}")

# --- STEP 6: TRAIN THE MODEL ---
model = KNeighborsClassifier(n_neighbors=best_k)
model.fit(X_train, y_train)

print(f"\n[5] Model Trained with K={best_k}")

# --- STEP 7: MAKE PREDICTIONS ---
predictions = model.predict(X_test)

# --- STEP 8: OUTPUT VALIDATION ---
acc = accuracy_score(y_test, predictions)
f1  = f1_score(y_test, predictions, average='weighted')

print(f"\n[6] Model Evaluation Results:")
print(f"    Accuracy : {acc * 100:.2f}%")
print(f"    F1 Score : {f1:.4f}")

print("\n    Classification Report:")
print(classification_report(y_test, predictions, target_names=iris.target_names))

# --- STEP 9: CONFUSION MATRIX ---
cm = confusion_matrix(y_test, predictions)

plt.figure(figsize=(7, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=iris.target_names,
    yticklabels=iris.target_names
)
plt.title('Confusion Matrix — KNN Classifier')
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.tight_layout()
plt.savefig('confusion_matrix.png')
plt.show()
print("\n    Confusion matrix saved as confusion_matrix.png")

# --- STEP 10: TEST WITH CUSTOM INPUT ---
print("\n[7] Custom Prediction Test:")
sample = np.array([[5.1, 3.5, 1.4, 0.2]])     # typical Setosa values
sample_scaled = scaler.transform(sample)
result = model.predict(sample_scaled)
print(f"    Input  : {sample[0]}")
print(f"    Predicted Species: {iris.target_names[result[0]]}")

print("\n" + "=" * 50)
print("   Project 2 Complete! Push to GitHub.")
print("=" * 50)