"""
This is the settings used by all the Other script files (never runs by itself)

The central setting for our project

all the settings, and configs are here hence changing anything here will be 
reflected in the whole project
"""

import os
from pathlib import Path


#PATHS
#__file__ selects the current file i.e. config.py
#parents[0] selects the sub-root of the file
#parents[1] selects the folder outside the folder, i.e. NepaliTweetsSentimentAnalysis
ROOT= Path(__file__).resolve().parents[1]


#If there is no NEPSENT_DATA_DIR env variable, it fall backs to ROOT/"data" or "results"
# Both can be overridden with environment variables (used for testing, or to
# point Colab/Kaggle at Google Drive without editing code).
DATA_DIR = Path(os.environ.get("NEPSENT_DATA_DIR", ROOT / "data"))
RESULTS_DIR = Path(os.environ.get("NEPSENT_RESULTS_DIR", ROOT / "results"))

RAW_DIR = DATA_DIR / "raw"            # put the downloaded dataset file here
SPLIT_DIR = DATA_DIR / "splits"       # created by make_splits.py
STOPWORDS_FILE = ROOT / "data" / "nepali_stopwords.txt"
MODEL_DIR = ROOT / "models"           # saved models for the demo (git-ignored)


#LABELS
LABELS = ["negative", "neutral", "positive"]
#Output: {
#     "negative": 0,
#     "neutral": 1,
#     "positive": 2
# }
LABEL2ID = {name: i for i, name in enumerate(LABELS)}

# How the raw file's labels map to our names. NepCov19Tweets uses -1/0/1.
#We can change mappings if the dataset uses something else (eg. 0/1/2)
RAW_LABEL_MAP = {-1: "negative", 0: "neutral", 1: "positive"}

#SPLIT
SPLIT_SEED = 42          # the ONE seed that fixes train/val/test for every run
TRAIN_FRAC = 0.70
VAL_FRAC = 0.15
TEST_FRAC = 0.15

# Training-set sizes for the learning curves ("full" = whole training pool).
SIZES = [500, 1000, 2000, 5000, "full"]

#Three seeds -> mean and standard deviation for every (model, size)
SEEDS= [13, 42, 2026]

# Hashtag handling during cleaning:
#   "keep_word" -> "#कोरोना" becomes "कोरोना" (keeps the sentiment-bearing word)
#   "remove"    -> the whole hashtag is deleted (what the proposal first said)
HASHTAG_MODE = "keep_word"

# ---------------------------------------------------------------- display names
MODEL_NAMES = {
    "lr": "TF-IDF + LR",
    "svm": "TF-IDF + SVM",
    "lr_char": "TF-IDF(char) + LR",
    "svm_char": "TF-IDF(char) + SVM",
    "bilstm": "BiLSTM",
    "mbert": "mBERT",
    "xlmr": "XLM-R",
}
MODEL_FAMILY = {
    "lr": "Classical ML",
    "svm": "Classical ML",
    "lr_char": "Classical ML",
    "svm_char": "Classical ML",
    "bilstm": "Deep learning",
    "mbert": "Transformer",
    "xlmr": "Transformer",
}
MODEL_ORDER = ["lr", "svm", "lr_char", "svm_char", "bilstm", "mbert", "xlmr"]

# get the subsets of the training dataset.
def parse_sizes(values):
    """Turn CLI strings like ['500', 'full'] into [500, 'full']."""
    out = []
    for v in values:
        v = str(v).strip().lower()
        out.append("full" if v == "full" else int(v))
    return out
