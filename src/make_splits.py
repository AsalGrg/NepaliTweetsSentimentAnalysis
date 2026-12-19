"""make_splits.py: STEP 1 of the whole project. Run it once, first.

IN PLAIN WORDS
  Takes the downloaded dataset and turns it into three clean, fixed files:
  tweets to LEARN from (train), tweets to CHECK settings on (val) and tweets
  for the FINAL EXAM (test). It also saves the shuffle order used later to
  build the small training sets (500, 1000, ...).

FLOW
  data/raw/<file>  ->  clean  ->  remove contradictions + duplicates
                   ->  split 70/15/15  ->  save CSVs + subset orders + stats

Step 1: clean the raw data and create the fixed train / val / test split.

Run once:   python -m src.make_splits
Then COMMIT data/splits/ to Git, so Colab, Kaggle and your laptop all train
and test on exactly the same tweets.

Outputs (in data/splits/):
  train_pool.csv, val.csv, test.csv      id, text, label
  subsets/order_seed{S}.csv              nested, stratified subset order
  split_stats.json                       every count you need for the paper
"""
import argparse
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src import config
from src.data import clean_text, load_raw, class_quotas


def main():
    # argparse reads options typed after the command, e.g. --raw myfile.csv
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=None, help="path to the raw dataset file")
    args = ap.parse_args()

    # read the dataset -> table with columns: text, label
    df, raw_path = load_raw(args.raw)
    # "stats" collects every number we report in the paper; saved at the end
    stats = {"raw_file": raw_path.name, "n_raw": int(len(df)),
             "raw_class_counts": df["label"].value_counts().to_dict(),
             "hashtag_mode": config.HASHTAG_MODE, "split_seed": config.SPLIT_SEED}

    # 1) clean: run clean_text() (from data.py) on every tweet
    df["text"] = df["text"].map(clean_text)
    # tweets that were ONLY a link or @name are now empty -> drop them
    empty = df["text"].str.len() == 0
    stats["n_empty_after_cleaning"] = int(empty.sum())
    df = df[~empty]

    # 2) identical text with DIFFERENT labels = contradictory labels -> drop all
    # count how many DIFFERENT labels each unique text has; >1 = contradiction
    n_labels = df.groupby("text")["label"].nunique()
    conflicting = set(n_labels[n_labels > 1].index)
    stats["n_conflicting_rows_removed"] = int(df["text"].isin(conflicting).sum())
    df = df[~df["text"].isin(conflicting)]

    # 3) exact duplicates -> keep one (prevents the same tweet in train AND test)
    before = len(df)
    df = df.drop_duplicates(subset="text", keep="first")
    stats["n_duplicates_removed"] = int(before - len(df))

    # give every remaining tweet a permanent ID number (0, 1, 2, ...)
    # so predictions can always be matched back to the exact tweet
    df = df.reset_index(drop=True)
    df.insert(0, "id", np.arange(len(df)))
    stats["n_clean"] = int(len(df))
    stats["clean_class_counts"] = df["label"].value_counts().to_dict()

    # 4) stratified 70 / 15 / 15 split, done ONCE with a fixed seed
    #    First cut: 70% train vs 30% "held out". Second cut: the 30% in half
    #    -> 15% val + 15% test. stratify= keeps class shares equal in each part;
    #    random_state= is the seed that makes the "random" split repeatable.
    hold_frac = config.VAL_FRAC + config.TEST_FRAC
    train, hold = train_test_split(df, test_size=hold_frac, stratify=df["label"],
                                   random_state=config.SPLIT_SEED)
    val, test = train_test_split(hold, test_size=config.TEST_FRAC / hold_frac,
                                 stratify=hold["label"], random_state=config.SPLIT_SEED)

    # save the three parts as CSV files (open them in Excel if you're curious)
    config.SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    for name, part in [("train_pool", train), ("val", val), ("test", test)]:
        part.sort_values("id").to_csv(config.SPLIT_DIR / f"{name}.csv", index=False,
                                      encoding="utf-8")
        stats[f"{name}_size"] = int(len(part))
        stats[f"{name}_class_counts"] = part["label"].value_counts().to_dict()

    # 5) nested subset order for each seed: shuffle each class separately and
    #    store each tweet's rank inside its class. A subset of size n takes the
    #    first quota_c tweets of every class c -> stratified AND nested.
    sub_dir = config.SPLIT_DIR / "subsets"
    sub_dir.mkdir(exist_ok=True)
    counts = train["label"].value_counts().to_dict()
    stats["subset_class_counts"] = {}
    for seed in config.SEEDS:                      # 3 seeds = 3 different shuffles
        rng = np.random.default_rng(seed)          # random generator fixed by the seed
        rows = []
        for label, group in train.groupby("label"):   # one class at a time
            ids = rng.permutation(group["id"].to_numpy())  # shuffle that class's IDs
            # class_rank 0, 1, 2, ... = position in the shuffled list
            rows.append(pd.DataFrame({"id": ids, "label": label,
                                      "class_rank": np.arange(len(ids))}))
        pd.concat(rows).to_csv(sub_dir / f"order_seed{seed}.csv", index=False)
    for size in config.SIZES:
        if size != "full" and size < len(train):
            stats["subset_class_counts"][str(size)] = class_quotas(counts, size)

    # 6) save all the numbers (for the paper's Dataset section) and print them
    with open(config.SPLIT_DIR / "split_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    print(json.dumps(stats, indent=2, ensure_ascii=False))
    print(f"\nSplits written to {config.SPLIT_DIR}. Screenshot this output (S8) "
          "and copy the numbers into the Dataset section of the paper.")


if __name__ == "__main__":
    main()
