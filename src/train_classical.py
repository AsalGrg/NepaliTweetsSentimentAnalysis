import time                                                     # NEW: for timing

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from src import config                                          # NEW: for SIZES, SEEDS, MODEL_FAMILY
from src.data import (load_split, get_train_subset, NepaliTokenizer,
                      load_stopwords, size_label)
from src.results import compute_metrices, is_done, append_result,save_predictions   # NEW

MODEL = "svm"

# ---- runs ONCE ----
train_pool = load_split("train_pool")
test = load_split("test")
stopwords = load_stopwords()

# ---- runs 15 times ----
for size in config.SIZES:
    for seed in config.SEEDS:

        # skip runs that are already saved (lets you stop and re-run safely)
        if is_done(MODEL, size_label(size), seed):
            print(f"[skip] {MODEL} size={size} seed={seed} already done")
            continue

        # 1. take the subset for this size and seed
        train = get_train_subset(train_pool, size, seed)

        # 2. TF-IDF (a fresh vectorizer every run: learns from this subset only)
        vectorizer = TfidfVectorizer(tokenizer=NepaliTokenizer(stopwords),
                                     token_pattern=None, lowercase=False,
                                     ngram_range=(1, 2), sublinear_tf=True)
        X_train = vectorizer.fit_transform(train["text"])
        X_test = vectorizer.transform(test["text"])
        val = load_split("val")
        X_val = vectorizer.transform(val["text"])
                       # NEW
        best_c = None
        best_score = -1
        best_model = None

        # finding the best weight for the model
        for c in [0.1, 1, 10, 100]:
            if MODEL == "lr":
                trial = LogisticRegression(C=c, max_iter=2000)
            else:
                trial = LinearSVC(C=c)

            start = time.time()
            trial.fit(X_train, train["label"])
            trial_time = time.time() - start

            score = compute_metrices(val["label"], trial.predict(X_val))["macro_f1"]
            print(f"   C={c}  val macro-F1={score:.4f}")

            if score > best_score:
                best_score = score
                best_c = c
                best_model = trial          # keep the winning model
                train_time = trial_time     # and how long it took

        print(f"   best C = {best_c}")
        model = best_model

        # 4. predict (and time it)
        start = time.time()                                     # NEW
        pred = model.predict(X_test)
        infer_ms_per_1k = (time.time() - start) * 1000 / len(test) * 1000   # NEW

        # 5. score, then SAVE instead of print
        row = {
            "model": MODEL,
            "family": config.MODEL_FAMILY[MODEL],
            "size": size_label(size),
            "n_train": len(train),
            "seed": seed,
            "hyperparams": f"C={best_c}",
            "train_time_s": train_time,
            "infer_ms_per_1k": infer_ms_per_1k,
            "n_params": model.coef_.size,      # number of learned weights
        }
        row.update(compute_metrices(test["label"], pred))   # adds macro_f1, accuracy, ...
        append_result(row)

        save_predictions(MODEL, size_label(size), seed, test, pred)