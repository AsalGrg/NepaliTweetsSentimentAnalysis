"""
This file is responsible for following things, after a model predicts:

    1. marks the prediction (macro-F1, accuracy, recall...)
    2. writes one line about the run into results/results_<model>.csv
    3. saves every single answer into results/predictions/ (for the
       confusion matrices and error analysis later)
    4. tells the trainer if a run is already done (is_done), so it is skipped

    
When each run finishes, a row is added to the results/results_results_<model>.csv. The trainers 
skips any (model, size, seed) that is already in the file
"""

import csv
import platform
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from src import config

# The columns of the results CSV (one row per training run)
FIELDS = (["model", "family", "size", "n_train", "seed", "macro_f1", "accuracy",
           "macro_precision", "macro_recall"]
          + [f"{m}_{c}" for c in config.LABELS for m in ("precision", "recall", "f1")]
          + ["train_time_s", "tune_time_s", "wall_time_s", "infer_ms_per_1k",
             "n_params", "epochs_run", "hyperparams", "hardware"])

def compute_metrices(y_true, y_pred):
    """
    Mark the model's answers against the correct labels.

      precision (per class) = of the tweets the model CALLED positive, how many were?
    recall    (per class) = of the tweets that ARE positive, how many did it find?
    F1        = balance of precision and recall (0 = useless, 1 = perfect)
    macro-F1  = average F1 of the 3 classes, each counted equally: so a model
                cannot score well by ignoring the small "neutral" class.
    """
    # per-class numbers (one value for each of negative / neutral / positive)
    p, r, f, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=config.LABELS, zero_division=0)
    # macro = simple average across the 3 classes
    mp, mr, mf, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=config.LABELS, average="macro", zero_division=0)
    out = {"macro_f1": mf, "accuracy": accuracy_score(y_true, y_pred),
           "macro_precision": mp, "macro_recall": mr}
    for i, c in enumerate(config.LABELS):
        out[f"precision_{c}"] = p[i]
        out[f"recall_{c}"] = r[i]
        out[f"f1_{c}"] = f[i]
    return out


def results_file(model, results_dir=None):
    """Path of this model's results CSV, e.g. results/results_svm.csv."""
    d =Path(results_dir or config.RESULTS_DIR)
    d.mkdir(parents=True, exist_ok=True)
    return d / f"results_{model}.csv"


def is_done(model, size, seed, results_dir=None):
    """True if this exact (model, size, seed) run is already in the results file."""
    path =results_file(model, results_dir)
    if not path.exists():
        return False
    df = pd.read_csv(path, dtype={"size": str})
    return ((df["model"] == model) & (df["size"] == str(size)) & (df["seed"] == seed)).any()


def append_result(row, results_dir=None):
    """Add ONE line (one finished run) to the end of the results CSV."""
    path = results_file(row["model"], results_dir)
    new = not path.exists()          # brand-new file -> write the header row first
    with open(path, "a", newline="", encoding="utf-8") as f:   # "a" = append, never overwrite
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in row.items()})
    print(f"[saved] {row['model']} size={row['size']} seed={row['seed']} "
          f"macro-F1={row['macro_f1']:.4f} acc={row['accuracy']:.4f} "
          f"train={row['train_time_s']:.1f}s")

def save_predictions(model, size, seed, test_df, y_pred, results_dir=None):
    """Save the model's answer for EVERY test tweet.

    File: results/predictions/<model>_n<size>_s<seed>.csv
    Columns: id, true (correct label), pred (model's answer)
    """
    folder = Path(results_dir or config.RESULTS_DIR) / "predictions"
    folder.mkdir(parents=True, exist_ok=True)        # create the folder if it doesn't exist

    out = pd.DataFrame({
        "id": test_df["id"].values,       # which tweet
        "true": test_df["label"].values,  # the correct answer
        "pred": list(y_pred),             # what the model said
    })
    out.to_csv(folder / f"{model}_n{size}_s{seed}.csv", index=False)