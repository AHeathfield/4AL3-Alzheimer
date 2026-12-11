"""
Hyperparameter tuning for the Alzheimer's disease classification model.

Data is split 80% train / 10% validation / 10% test. Tuning only ever scores
models on the validation set; the test set is held out (fixed by TEST_SEED)
and is only evaluated on the final chosen model in train.py.
"""
import csv
import itertools
import os
import datetime
import ast
import hashlib
import time
from collections import defaultdict
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score
from skimage import io, color, transform
from skimage.feature import hog

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "..", "normal_dataset")
OUTPUT_DIR = os.path.join(BASE_DIR, "..", "output")
RESULTS_FILE = os.path.join(OUTPUT_DIR, "tuning_results.csv")
RECOVERY_FILE = os.path.join(OUTPUT_DIR, "tuning_results_recovery.csv")
IMG_EXTS = (".jpg", ".jpeg", ".png")

# 80% train / 10% validation / 10% test (fractions of the full dataset).
# The test set is always split off with TEST_SEED, so it is identical for every
# tuning run and for train.py, no matter which tuning seed is used.
VAL_SPLIT = 0.1
TEST_SPLIT = 0.1
TEST_SEED = 42

# Add values to any list to test them.
# The total number of runs is the product of the list lengths
# Chosen from old_tuning_results.csv (pre-dedup, 80/20 split) and a timing benchmark:
#  - alpha: larger was always better (0.1 > 0.01 > 0.001); alpha <= 0.01 does not
#    converge within 1000 epochs and is slow, so the range is moved up
#  - max_iter 3000 and tol 1e-2/1e-4 never beat max_iter 1000, tol 1e-3
#  - img_size (96, 96) and pixels_per_cell (16, 16) were always worse
# note: parameters that are listed in report but not here were removed because they were always worse
PARAM_GRID = {
    # hyperparameters
    "seed": [42, 999, 100],
    "alpha": [0.03, 0.1, 0.3, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0],
    "max_iter": [1000],
    "tol": [1e-3],
    # preprocessing parameters
    "img_size": [(128, 128), (160, 160)],
    "orientations": [9, 12],
    "pixels_per_cell": [(6, 6), (8, 8)],
    "cells_per_block": [(2, 2), (3, 3)],
}
PREPROCESSING_PARAMS = ("img_size", "orientations", "pixels_per_cell", "cells_per_block")

FIELDNAMES = [
    "model_id",
    "config_id",
    "combination_key",
    "val_split",
    "test_split",
    *PARAM_GRID,
    "n_features",
    "n_iter",
    "converged",
    "fit_seconds",
    "train_accuracy",
    "val_accuracy",
    "train_accuracy_mean",
    "val_accuracy_mean",
    "val_accuracy_std",
    "runs_in_group",
]


def main():
    # load class names from DATA_DIR
    class_names = sorted(
        d for d in os.listdir(DATA_DIR) if os.path.isdir(os.path.join(DATA_DIR, d))
    )
    if not class_names:
        raise SystemExit(f"No class folders found inside {DATA_DIR!r}. Check DATA_DIR.")
    print("Classes found:", class_names)

    if not (0 < VAL_SPLIT < 1 and 0 < TEST_SPLIT < 1 and VAL_SPLIT + TEST_SPLIT < 1):
        raise ValueError(f"Invalid splits: VAL_SPLIT={VAL_SPLIT}, TEST_SPLIT={TEST_SPLIT}")

    # load parameter combinations and filter out those already completed
    parameter_names = list(PARAM_GRID)
    combinations = [
        dict(zip(parameter_names, values))
        for values in itertools.product(*(PARAM_GRID[name] for name in parameter_names))
    ]

    existing_results = load_results()
    known_keys = {row["combination_key"] for row in existing_results}
    pending_combinations = [
        parameters for parameters in combinations
        if combination_key(parameters) not in known_keys
    ]
    # group runs by preprocessing settings so each feature set is built once
    # and only one feature set is held in memory at a time
    pending_combinations.sort(key=lambda p: tuple(repr(p[name]) for name in PREPROCESSING_PARAMS))
    print(
        f"Found {len(existing_results)} saved results; "
        f"{len(pending_combinations)} combinations remain"
    )

    next_model_id = max((row["model_id"] for row in existing_results), default=0) + 1
    start_time = datetime.datetime.now()

    cached_key, X, y = None, None, None
    results = existing_results
    for run_number, parameters in enumerate(pending_combinations, start=1):
        preprocessing_key = tuple(parameters[name] for name in PREPROCESSING_PARAMS)
        if preprocessing_key != cached_key:
            X = y = None    # free the previous feature set before building the next
            print(f"\nPreprocessing {dict(zip(PREPROCESSING_PARAMS, preprocessing_key))} ...")
            X, y = preprocess(
                class_names,
                img_size=parameters["img_size"],
                hog_params={
                    "orientations": parameters["orientations"],
                    "pixels_per_cell": parameters["pixels_per_cell"],
                    "cells_per_block": parameters["cells_per_block"],
                },
            )
            cached_key = preprocessing_key
            print(f"Features: {X.shape}")

        metrics = train(
            X,
            y,
            seed=parameters["seed"],
            alpha=parameters["alpha"],
            max_iter=parameters["max_iter"],
            tol=parameters["tol"],
        )
        result = {
            "model_id": next_model_id,
            "config_id": config_id(parameters),
            "combination_key": combination_key(parameters),
            "val_split": VAL_SPLIT,
            "test_split": TEST_SPLIT,
            **parameters,
            "n_features": X.shape[1],
            **metrics,
        }
        next_model_id += 1
        results.append(result)
        save_results(results)

        elapsed = datetime.datetime.now() - start_time
        remaining = elapsed / run_number * (len(pending_combinations) - run_number)
        print(
            f"[{run_number}/{len(pending_combinations)}] "
            f"val_accuracy={metrics['val_accuracy']:.4f} "
            f"train_accuracy={metrics['train_accuracy']:.4f} "
            f"n_iter={metrics['n_iter']} fit={metrics['fit_seconds']:.1f}s "
            f"parameters={parameters}"
            f"\ntime_elapsed={elapsed} est_remaining={remaining}"
        )

    time_elapsed = datetime.datetime.now() - start_time
    print(f"\nTuning completed in {time_elapsed}.")

    save_results(results)
    print(f"\nSaved sorted results to {RESULTS_FILE}")
    print("\nBest configurations (mean validation accuracy over seeds):")
    shown = set()
    for result in results:
        if result["config_id"] in shown:
            continue
        shown.add(result["config_id"])
        print(
            f"config_id={result['config_id']}, "
            f"val_mean={float(result['val_accuracy_mean']):.4f}, "
            f"val_std={float(result['val_accuracy_std']):.4f}, "
            f"train_mean={float(result['train_accuracy_mean']):.4f}, "
            f"runs={result['runs_in_group']}, "
            + ", ".join(f"{name}={result[name]}" for name in PARAM_GRID if name != "seed")
        )
        if len(shown) == 10:
            break


def combination_key(parameters):
    """Create a stable key that can be used to resume a tuning run."""
    full = {**parameters, "val_split": VAL_SPLIT, "test_split": TEST_SPLIT}
    return repr(sorted(full.items()))


def config_id(parameters):
    """Short id shared by every seed of the same configuration."""
    key = combination_key({k: v for k, v in parameters.items() if k != "seed"})
    return hashlib.md5(key.encode()).hexdigest()[:8]


def save_results(results):
    """Save results and checkpoint after every completed model."""
    if not results:
        return

    groups = defaultdict(list)
    for result in results:
        groups[result["config_id"]].append(result)

    for group in groups.values():
        val_accuracies = [float(r["val_accuracy"]) for r in group]
        train_accuracies = [float(r["train_accuracy"]) for r in group]
        for result in group:
            result["train_accuracy_mean"] = np.mean(train_accuracies)
            result["val_accuracy_mean"] = np.mean(val_accuracies)
            result["val_accuracy_std"] = np.std(val_accuracies)
            result["runs_in_group"] = len(group)

    # best config first; rows of the same config stay together
    results.sort(
        key=lambda r: (-r["val_accuracy_mean"], r["config_id"], -r["val_accuracy"])
    )
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    try:
        write_results_file(RESULTS_FILE, results, FIELDNAMES)
        output_file = RESULTS_FILE
    except PermissionError:
        write_results_file(RECOVERY_FILE, results, FIELDNAMES)
        output_file = RECOVERY_FILE
        print(
            f"Could not write {RESULTS_FILE}. "
            f"Saved results to {RECOVERY_FILE} instead. "
            "Close the CSV in Excel and copy the recovery file over it later."
        )
    print(f"Saved checkpoint to {output_file}")


def write_results_file(path, results, fieldnames):
    with open(path, "w", newline="", encoding="utf-8") as results_file:
        writer = csv.DictWriter(results_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)


def load_results():
    """Load prior results so combinations are not ran twice."""
    if not os.path.exists(RESULTS_FILE):
        return []

    with open(RESULTS_FILE, newline="", encoding="utf-8") as results_file:
        rows = list(csv.DictReader(results_file))

    missing = set(FIELDNAMES) - set(rows[0]) if rows else set()
    if missing:
        raise SystemExit(
            f"{RESULTS_FILE} is missing columns {sorted(missing)} (old format?). "
            "Rename or move it before tuning."
        )

    for row in rows:
        for name in PARAM_GRID:
            row[name] = parse_csv_parameter(name, row[name])
        for name in ("model_id", "runs_in_group", "n_features", "n_iter"):
            row[name] = int(float(row[name]))
        for name in ("val_split", "test_split", "fit_seconds", "train_accuracy", "val_accuracy",
                     "train_accuracy_mean", "val_accuracy_mean", "val_accuracy_std"):
            row[name] = float(row[name])
        row["converged"] = row["converged"] == "True"
    return rows


def parse_csv_parameter(name, value):
    if name in {"seed", "max_iter", "orientations"}:
        return int(value)
    if name in {"alpha", "tol"}:
        return float(value)
    return ast.literal_eval(value)


def preprocess(
    class_names,
    img_size=(128, 128),
    hog_params=None,
):
    """
    Preprocess images: read, convert to grayscale, resize, extract HOG features, and return features and labels.
    """
    if hog_params is None:
        hog_params = {
            "orientations": 9,
            "pixels_per_cell": (8, 8),
            "cells_per_block": (2, 2),
        }

    image_paths, labels = [], []
    for label, cls in enumerate(class_names):   # loop over each class folder, label=0,1,..., cls=folder name (class name)
        folder = os.path.join(DATA_DIR, cls)
        files = sorted(f for f in os.listdir(folder) if f.lower().endswith(IMG_EXTS))   # all files in the folder that end with acceptable extensions
        image_paths += [os.path.join(folder, fname) for fname in files]
        labels += [label] * len(files)

    X = None
    for i, path in enumerate(image_paths):
        img = io.imread(path)
        if img.ndim == 3:   # if image has 3 dimensions (color image), convert to grayscale
            img = color.rgb2gray(img[..., :3])
        img = transform.resize(img, img_size, anti_aliasing=True)
        features = hog(img, **hog_params)
        if X is None:   # preallocate float32 matrix (large HOG settings would not fit as float64 lists)
            X = np.empty((len(image_paths), features.shape[0]), dtype=np.float32)
        X[i] = features

    y = np.array(labels)
    return X, y


def split_indices(y, seed):
    """
    Return (train_idx, val_idx, test_idx) for an 80/10/10 stratified split.
    The test indices depend only on TEST_SEED, so the test set never changes;
    seed only changes how the remaining data is divided into train/val.
    """
    all_idx = np.arange(len(y))
    trainval_idx, test_idx = train_test_split(
        all_idx, test_size=TEST_SPLIT, stratify=y, random_state=TEST_SEED
    )
    train_idx, val_idx = train_test_split(
        trainval_idx,
        test_size=VAL_SPLIT / (1 - TEST_SPLIT),     # 10% of total = 1/9 of the remaining 90%
        stratify=y[trainval_idx],
        random_state=seed,
    )
    return train_idx, val_idx, test_idx


def train(
    X,
    y,
    seed,
    alpha,
    max_iter,
    tol
):
    """
    Train the linear SVM (hinge loss, SGD) with given hyperparameters and
    evaluate it on the validation set. The test set is not used here.
    """
    train_idx, val_idx, _ = split_indices(y, seed)
    X_train, y_train = X[train_idx], y[train_idx]
    X_val, y_val = X[val_idx], y[val_idx]

    scaler = StandardScaler(copy=False)     # X_train/X_val are already copies
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)

    # train linear svm (hinge loss) using SGD; n_jobs=-1 fits the 4 one-vs-rest
    # classifiers in parallel (same result as n_jobs=1, just faster)
    classifier = SGDClassifier(
        loss="hinge", alpha=alpha, max_iter=max_iter, tol=tol, random_state=seed, n_jobs=-1
    )
    start = time.perf_counter()
    classifier.fit(X_train, y_train)
    fit_seconds = time.perf_counter() - start

    return {
        "n_iter": int(classifier.n_iter_),
        "converged": bool(classifier.n_iter_ < max_iter),
        "fit_seconds": fit_seconds,
        "train_accuracy": accuracy_score(y_train, classifier.predict(X_train)),
        "val_accuracy": accuracy_score(y_val, classifier.predict(X_val)),
    }


if __name__ == "__main__":
    main()
