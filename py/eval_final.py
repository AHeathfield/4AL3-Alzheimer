"""Evaluate the final configuration on the fixed test set with each tuning seed,
and save a confusion matrix pooled over the three seeds."""
import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from tuning import split_indices

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "..", "output")
data = np.load(os.path.join(OUTPUT_DIR, "features.npz"))
X, y = data["X"], data["y"]
names = [str(n) for n in data["class_names"]]
labels = ["Non", "Very Mild", "Mild", "Moderate"]
print("Features:", X.shape)

test_accs, cm_total = [], np.zeros((4, 4), dtype=int)
for seed in (42, 100, 999):
    tr, va, te = split_indices(y, seed)
    if seed == 42:
        for split_name, idx in (("train", tr), ("val", va), ("test", te)):
            print(f"{split_name:5s} n={len(idx):4d} per class={np.bincount(y[idx]).tolist()}")
    sc = StandardScaler()
    Xtr, Xva, Xte = sc.fit_transform(X[tr]), sc.transform(X[va]), sc.transform(X[te])
    clf = SGDClassifier(loss="hinge", alpha=2.0, max_iter=1000, tol=1e-3,
                        random_state=seed, n_jobs=-1).fit(Xtr, y[tr])
    pred = clf.predict(Xte)
    acc = accuracy_score(y[te], pred)
    test_accs.append(acc)
    cm = confusion_matrix(y[te], pred)
    cm_total += cm
    print(f"\nseed={seed} train={accuracy_score(y[tr], clf.predict(Xtr)):.4f} "
          f"val={accuracy_score(y[va], clf.predict(Xva)):.4f} test={acc:.4f}")
    print(classification_report(y[te], pred, target_names=names, digits=3))
    print(cm)

print(f"\nTest accuracy: mean={np.mean(test_accs):.4f} std={np.std(test_accs):.4f}")

# confusion matrix pooled over seeds, as % of each true class
cm_pct = 100 * cm_total / cm_total.sum(axis=1, keepdims=True)
plt.figure(figsize=(5, 4))
sns.heatmap(cm_pct, annot=True, fmt=".1f", cmap="Blues", vmin=0, vmax=100,
            xticklabels=labels, yticklabels=labels, cbar_kws={"label": "% of true class"})
plt.xlabel("Predicted")
plt.ylabel("True")
plt.tight_layout()
out = os.path.join(OUTPUT_DIR, "confusion_matrix_final.png")
plt.savefig(out, dpi=200)
print("Saved", out)


# nearest-neighbour distance analysis (to check for duplicates / near-duplicates in test set)
from sklearn.neighbors import NearestNeighbors
tr, va, te = split_indices(y, 42)
nn = NearestNeighbors(n_neighbors=1).fit(X[tr])
dist, idx = nn.kneighbors(X[te])
d = dist.ravel()
print("\nTest-to-train nearest-neighbour distance percentiles (0/5/25/50%):",
      np.percentile(d, [0, 5, 25, 50]).round(3))
for c, name in enumerate(names):
    m = y[te] == c
    print(f"{name:20s} median NN distance={np.median(d[m]):.3f}  "
          f"same-class NN={np.mean(y[tr][idx[m].ravel()] == c):.2%}")