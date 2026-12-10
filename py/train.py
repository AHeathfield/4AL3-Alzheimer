"""
Loads features.npz (made by preprocess.py)
and trains/evaluates the linear SVM (hinge loss, SGD) for the CHOSEN model.

Uses the same 80/10/10 train/val/test split as tuning.py (split_indices), so the
test set here is exactly the set that tuning never looked at. Only run the test
evaluation on the final model chosen from tuning_results.csv, and make sure
preprocess.py uses the same IMG_SIZE / HOG settings as that model.
"""
import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from tuning import split_indices, VAL_SPLIT, TEST_SPLIT

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FEATURES_FILE = os.path.join(BASE_DIR, "..", "output", "features.npz")
OUTPUT_DIR = os.path.join(BASE_DIR, "..", "output")

# set these to the best configuration from tuning_results.csv
SEED = 100    # hard-coded seed for reproducible result (train/val split + SGD); test set is fixed regardless
ALPHA = 2.0   # regularization strength for SGDClassifier
MAX_ITER = 1000   # max num iterations for SGDClassifier
TOL = 0.001   # stopping criterion for SGDClassifier

data = np.load(FEATURES_FILE)
X, y = data["X"], data["y"]
class_names = list(data["class_names"])
print("Loaded", X.shape, "classes:", class_names)

train_idx, val_idx, test_idx = split_indices(y, SEED)
print(f"Split: train={len(train_idx)}, val={len(val_idx)} ({VAL_SPLIT:.0%}), test={len(test_idx)} ({TEST_SPLIT:.0%})")
X_train, y_train = X[train_idx], y[train_idx]
X_val, y_val = X[val_idx], y[val_idx]
X_test, y_test = X[test_idx], y[test_idx]

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)
X_test = scaler.transform(X_test)

# train linear svm (hinge loss) using SGD
classifier = SGDClassifier(loss="hinge", alpha=ALPHA, max_iter=MAX_ITER, tol=TOL, random_state=SEED, n_jobs=-1)
classifier.fit(X_train, y_train)

# evaluate on train, validation and test set
train_pred = classifier.predict(X_train)
val_pred = classifier.predict(X_val)
test_pred = classifier.predict(X_test)
print(f"Train accuracy:      {accuracy_score(y_train, train_pred):.4f}")
print(f"Validation accuracy: {accuracy_score(y_val, val_pred):.4f}")
print(f"Test accuracy:       {accuracy_score(y_test, test_pred):.4f}   (baseline to beat: 0.7421)\n")
print(classification_report(y_test, test_pred, target_names=class_names))

# genereate confusion matrix and save to file
CONFUSION_MATRIX_OUTPUT = os.path.join(OUTPUT_DIR, "confusion_matrix.png")
cm = confusion_matrix(y_test, test_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=class_names, yticklabels=class_names)
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("Confusion matrix (test set)")
plt.tight_layout()
plt.savefig(CONFUSION_MATRIX_OUTPUT, dpi=200)
print("Saved confusion_matrix.png to", CONFUSION_MATRIX_OUTPUT)
