'''This is the utility toolbox for handling the dataset (Tweets)
Its functions are used by other scripts, or notebooks but never run by itself

The scripts that use the tools from this file are:

clean_text()        -> cleans one tweet (removing hashtags, @mentions, linKs...)
NepaliTokenizer     -> its helps to chop a tweet into words (used by TF-IDF and BiLSTM)
load_raw()          -> it reads the raw dataset
load_split()        -> it reads train_pool.csv / val.csv / test.csv
get_train_subset()  -> it gives the 500/1000/2000/5000 and full training dataset

Where it helps in the systematic flow
    make_splits.py uses it to clean, and load the raw data
    every train_*.py uses it to load the split, and get training data subset.

'''

import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

from src import config

#FOR CLEANING
#These are the regex, that finds the similar patterns (links, hashtags, mentions)
URL_RE = re.compile(r"https?://\S+|www\.\S+")   # finds links like https://t.co/abc
MENTION_RE = re.compile(r"@\w+")                # finds @usernames
HASHTAG_RE = re.compile(r"#(\S+)")              # finds #hashtags (the word is kept in (...))
RT_RE = re.compile(r"\bRT\b")                   # finds the retweet marker "RT"
WS_RE = re.compile(r"\s+")                      # finds runs of spaces/newlines


def clean_text(text, hashtag_mode= None):
    """Light cleans the text which is used by ALL MODELS
    - Unicode NFC normalisation (Devanagari can encode the same glyph in
      more than one way; NFC makes them identical)
    - remove URLs, @mentions, the 'RT' marker
    - hashtags: keep the word or remove it (see config.HASHTAG_MODE)
    - collapse whitespace
    """
    hashtag_mode = hashtag_mode or config.HASHTAG_MODE
        # make identical-looking Nepali letters identical inside the computer too
    text = unicodedata.normalize("NFC", str(text))
    # .sub(" ", text) = "replace every match with a space"
    text = URL_RE.sub(" ", text)
    text = MENTION_RE.sub(" ", text)
    text = RT_RE.sub(" ", text)
    if hashtag_mode == "remove":
        text = HASHTAG_RE.sub(" ", text)          # delete the whole hashtag
    else:
        # keep the word: "#कोरोना_भाइरस" -> "कोरोना भाइरस"
        text = HASHTAG_RE.sub(lambda m: m.group(1).replace("_", " "), text)
    return WS_RE.sub(" ", text).strip()           # many spaces -> one; trim the ends


# IMPORTANT: Devanagari vowel signs (matras, e.g. ा ि ी ु) are Unicode "marks",
# not "letters", so the default regex \w (and scikit-learn's default
# token_pattern) splits words like "राम्रो" into fragments. We therefore keep
# the whole Devanagari block explicitly and split on whitespace only.
DEVANAGARI_DANDA = re.compile(r"[।॥]")          # । ॥
NON_WORD = re.compile(r"[^\wऀ-ॣ०-ॿ]+")  # keep Devanagari


class NepaliTokenizer:
    """Whitespace tokenizer that keeps Devanagari words whole.

    A class (not a lambda) so a fitted TF-IDF pipeline can be saved with joblib.
    """

    def __init__(self, stopwords=None):
        # remember which words to throw away (empty = keep every word)
        self.stopwords = set(stopwords or [])

    def __call__(self, text):
        # Example: "खोप राम्रो छ, तर बेड छैन।" -> ["खोप", "राम्रो", "तर", "बेड", "छैन"]
        # ("छ" removed because it is a stopword)
        text = DEVANAGARI_DANDA.sub(" ", text.lower())   # Nepali full stop । -> space
        text = NON_WORD.sub(" ", text)                   # punctuation -> space
        return [t for t in text.split() if t not in self.stopwords]  # split on spaces


# ------------------------------------------------------------------ raw loading
# Different copies of the dataset name their columns differently, so we try a
# list of likely names and use the first one that exists.
TEXT_CANDIDATES = ["Sentences", "sentences", "Sentence", "text", "Text",
                   "tweet", "Tweet", "tweets", "Tweets"]
LABEL_CANDIDATES = ["Sentiment", "sentiment", "label", "Label", "labels",
                    "polarity", "Polarity", "class"]


def load_stopwords(path=None):
    """Read data/nepali_stopwords.txt into a set (lines starting with # are skipped)."""
    path = Path(path or config.STOPWORDS_FILE)
    if not path.exists():
        return set()
    words = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            words.add(unicodedata.normalize("NFC", line))
    return words


def _read_any(path):
    """Open the file with the right pandas reader for its type (.csv, .xlsx, ...)."""
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix in (".tsv", ".txt"):
        return pd.read_csv(path, sep="\t")
    if suffix in (".xlsx", ".xls"):
        return pd.read_excel(path)
    if suffix == ".json":
        return pd.read_json(path)
    if suffix == ".jsonl":
        return pd.read_json(path, lines=True)
    if suffix == ".parquet":
        return pd.read_parquet(path)
    raise ValueError(f"Unsupported file type: {path}")


def find_raw_file():
    """Return the first data file found in data/raw/."""
    files =[p for p in sorted(config.RAW_DIR.glob("*"))
             if p.suffix.lower() in (".csv", ".tsv", ".txt", ".xlsx", ".xls",
                                     ".json", ".jsonl", ".parquet")]
    if not files:
        raise FileNotFoundError(
            f"No dataset file found in {config.RAW_DIR}. Download "
            "NepCov19Tweets and put the file there (see README).")
    return files[0]


def map_label(value):
    """Map a raw label to 'negative' / 'neutral' / 'positive'.

    Accepts words ("Positive", "pos") or numbers (-1 / 0 / 1 via RAW_LABEL_MAP).
    Returns None if it cannot tell; load_raw() then stops with an error.
    """
    if isinstance(value, str):
        v = value.strip().lower()
        for name in config.LABELS:
            if v == name or v == name[:3]:
                return name
        try:
            value = int(float(v))
        except ValueError:
            return None
    try:
        return config.RAW_LABEL_MAP.get(int(value))
    except (TypeError, ValueError):
        return None

def load_raw(path=None):
    """Read the raw dataset and return a DataFrame with columns text, label."""
    path = Path(path) if path else find_raw_file()
    df = _read_any(path)      # df = "DataFrame" = a table, like an Excel sheet
    # pick the first column name from our lists that exists in this file
    text_col = next((c for c in TEXT_CANDIDATES if c in df.columns), None)
    label_col = next((c for c in LABEL_CANDIDATES if c in df.columns), None)
    if text_col is None or label_col is None:
        raise ValueError(
            f"Could not find text/label columns in {path.name}. Columns are: "
            f"{list(df.columns)}. Add the right names to TEXT_CANDIDATES / "
            "LABEL_CANDIDATES in src/data.py.")
    # build a clean 2-column table: text + label name
    out = pd.DataFrame({"text": df[text_col].astype(str),
                        "raw_label": df[label_col]})
    out["label"] = out["raw_label"].map(map_label)   # -1/0/1 -> negative/neutral/positive
    # safety check: refuse to continue if any label could not be understood
    unknown = out["label"].isna().sum()
    if unknown:
        seen = sorted(out.loc[out["label"].isna(), "raw_label"].astype(str).unique())[:10]
        raise ValueError(
            f"{unknown} rows have labels that RAW_LABEL_MAP does not cover "
            f"(examples: {seen}). Check the dataset card and edit "
            "RAW_LABEL_MAP in src/config.py.")
    print(f"Loaded {len(out)} rows from {path.name} "
          f"(text column '{text_col}', label column '{label_col}')")
    return out[["text", "label"]], path


# ------------------------------------------------------------------ splits
def load_split(name):
    """name in {'train_pool', 'val', 'test'} -> DataFrame(id, text, label)."""
    path = config.SPLIT_DIR / f"{name}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing. Run: python -m src.make_splits")
    return pd.read_csv(path)


def class_quotas(label_counts, n):
    """How many tweets of each class go into a subset of size n.

    Example: pool is 45% positive, 35% negative, 20% neutral and n = 500
             -> {"positive": 225, "negative": 175, "neutral": 100}
    Rounding leftovers go to the classes with the biggest fractions, so the
    total is always exactly n.
    """
    total = sum(label_counts.values())
    exact = {c: n * k / total for c, k in label_counts.items()}
    quotas = {c: int(np.floor(v)) for c, v in exact.items()}
    leftover = n - sum(quotas.values())
    for c in sorted(exact, key=lambda c: exact[c] - quotas[c], reverse=True)[:leftover]:
        quotas[c] += 1
    return quotas


def get_train_subset(train_pool, size, seed):
    """Return the stratified training subset for (size, seed).

    Subsets are NESTED: for a given seed, the 500-tweet subset is contained in
    the 1000-tweet subset, which is contained in the 2000 one, and so on. So a
    change between sizes comes from the added data, not from a different draw.
    The order is fixed by subsets/order_seed{seed}.csv (made by make_splits).
    """
    if size == "full":
        return train_pool.copy()                 # "full" = every training tweet
    # the shuffled order saved by make_splits.py for this seed
    order = pd.read_csv(config.SPLIT_DIR / "subsets" / f"order_seed{seed}.csv")
    if size > len(train_pool):
        raise ValueError(f"Subset size {size} > training pool {len(train_pool)}")
    counts = train_pool["label"].value_counts().to_dict()
    quotas = class_quotas(counts, size)          # e.g. 225 pos / 175 neg / 100 neu
    # keep tweet if its position in its class's shuffled list is below the quota
    # (first 225 positives, first 175 negatives, ...). Bigger n = longer prefix,
    # which is why the subsets are nested.
    keep = order[order.apply(lambda r: r["class_rank"] < quotas[r["label"]], axis=1)]
    subset = train_pool[train_pool["id"].isin(set(keep["id"]))]
    assert len(subset) == size, (len(subset), size)
    return subset.copy()


def size_label(size):
    """500 -> "500", "full" -> "full" (the text form saved in results files)."""
    return "full" if size == "full" else str(size)
