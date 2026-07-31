"""
EVALUATE MODEL ACCURACY (no retraining)
=========================================
Loads your already-trained danger_model.keras and the same X.npy/y.npy
used for training, recreates the identical train/test split (same
random_state=42 as train_cnn.py), and reports full accuracy metrics.

Run this in your FYP folder:

    python evaluate_model.py
"""

import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score, roc_curve
)
import matplotlib.pyplot as plt

# ==================================================
# LOAD DATA + MODEL
# ==================================================

print("Loading X.npy / y.npy ...")
X = np.load("X.npy")
y = np.load("y.npy")
X = X[..., np.newaxis].astype(np.float32)

print(f"Total samples: {len(X)}  (danger={np.sum(y==1)}, normal={np.sum(y==0)})")

# SAME split as train_cnn.py — so this is the exact held-out test set
# the model has never seen weights updated from.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Test set size: {len(X_test)}  (danger={np.sum(y_test==1)}, normal={np.sum(y_test==0)})")

print("\nLoading danger_model.keras ...")
model = tf.keras.models.load_model("danger_model.keras")

# ==================================================
# PREDICT
# ==================================================

y_pred_probs = model.predict(X_test, verbose=0).flatten()

THRESHOLD = 0.35   # matches live_detection.py / TFLiteHelper.kt threshold
y_pred = (y_pred_probs > THRESHOLD).astype(int)

# ==================================================
# METRICS
# ==================================================

acc  = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred)
rec  = recall_score(y_test, y_pred)
f1   = f1_score(y_test, y_pred)
auc  = roc_auc_score(y_test, y_pred_probs)

print("\n" + "=" * 50)
print(f"ACCURACY METRICS  (threshold = {THRESHOLD})")
print("=" * 50)
print(f"  Accuracy  : {acc:.4f}")
print(f"  Precision : {prec:.4f}   (of predicted danger, how many were real)")
print(f"  Recall    : {rec:.4f}   (of real danger, how many were caught)")
print(f"  F1-Score  : {f1:.4f}")
print(f"  ROC-AUC   : {auc:.4f}   (threshold-independent separability)")

print("\nConfusion Matrix:")
cm = confusion_matrix(y_test, y_pred)
print(cm)
print(f"  True Negatives  (normal correctly ignored) : {cm[0][0]}")
print(f"  False Positives (false alarms)             : {cm[0][1]}")
print(f"  False Negatives (missed dangers)           : {cm[1][0]}")
print(f"  True Positives  (danger correctly detected): {cm[1][1]}")

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['normal', 'danger']))

# ==================================================
# SANITY CHECK — silence & noise (should be near 0)
# ==================================================

print("=" * 50)
print("SANITY CHECK (silence / noise)")
print("=" * 50)
silence = np.zeros((1, 40, 100, 1), dtype=np.float32)
noise   = (np.random.randn(1, 40, 100, 1) * 0.1).astype(np.float32)
print(f"  Silence confidence : {model.predict(silence, verbose=0)[0][0]:.4f}")
print(f"  Noise confidence   : {model.predict(noise, verbose=0)[0][0]:.4f}")

# ==================================================
# PLOTS
# ==================================================

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Confusion matrix heatmap
im = axes[0].imshow(cm, cmap='Blues')
axes[0].set_xticks([0, 1]); axes[0].set_xticklabels(['normal', 'danger'])
axes[0].set_yticks([0, 1]); axes[0].set_yticklabels(['normal', 'danger'])
axes[0].set_xlabel('Predicted'); axes[0].set_ylabel('Actual')
axes[0].set_title('Confusion Matrix')
for i in range(2):
    for j in range(2):
        axes[0].text(j, i, str(cm[i][j]), ha='center', va='center',
                     color='white' if cm[i][j] > cm.max()/2 else 'black', fontsize=14)

# ROC curve
fpr, tpr, _ = roc_curve(y_test, y_pred_probs)
axes[1].plot(fpr, tpr, label=f'AUC = {auc:.4f}')
axes[1].plot([0, 1], [0, 1], 'k--', alpha=0.3)
axes[1].set_xlabel('False Positive Rate')
axes[1].set_ylabel('True Positive Rate')
axes[1].set_title('ROC Curve')
axes[1].legend()

plt.tight_layout()
plt.savefig('accuracy_evaluation.png', dpi=120)
print("\n📈 Saved: accuracy_evaluation.png")
print("\n✅ Done.")
