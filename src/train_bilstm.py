from collections import Counter
import torch
from torch import nn
import random
import copy

from src import config
from src.results import compute_metrices

PAD=0 # ID for padding(fillers)
UNK= 1 # ID for unknown words

class Vocab:
    "Giving every word in the Training tweets its own ID number"

    def __init__(self, tokenized_tweets):
        #counts how often each word appears in training tweets
        counts= Counter()

        for words in tokenized_tweets:
            counts.update(words)

        # 2. the word list: the 2 special words first, then the real words
        #    (most common first)
        self.words = ["<pad>", "<unk>"]
        for word, count in counts.most_common():
            self.words.append(word)

        # 3. the reverse lookup: word -> ID
        self.word_to_id = {}
        for number, word in enumerate(self.words):
            self.word_to_id[word] = number

    def encode (self, words, max_len= 60):
        "Turn a list of words into a list of IDs (not more than max_len)"
        ids = []
        for word in words[:max_len]:
            ids.append(self.word_to_id.get(word, UNK))   # unknown word -> 1
        if len(ids) == 0:          # an empty tweet still needs something
            ids = [UNK]
        return ids

    def __len__(self):
        """len(vocab) = how many words it knows (including the 2 special ones)."""
        return len(self.words)

class BiLSTMClassifier (nn.Module):
    "Embedding -> BiLSTM -> max-pooling -> Linear"

    def __init__(self, vocab_size, emb_dim =128, hidden=128, n_classes=3, dropout=0.3):
        super().__init__()

        # Layer 1: each word ID -> a list of 128 learned numbers
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD)
        # Layer 2: reads the words in order, in both directions
        self.lstm = nn.LSTM(emb_dim, hidden, batch_first=True, bidirectional=True)
        # Dropout: randomly switches off 30% of the numbers during training
        self.drop = nn.Dropout(dropout)
        # Layer 4: summary (256 numbers) -> 3 scores
        self.fc = nn.Linear(2 * hidden, n_classes)

    def forward(self, x):
        """What happens to a batch of tweets on its way through the model."""
        emb = self.emb(x)                       # IDs -> meanings
        out, _ = self.lstm(emb)                 # read in both directions
        mask = (x != PAD).unsqueeze(-1)         # where the real words are
        out = out.masked_fill(~mask, -1e9)      # make padding positions very small
        summary = out.max(dim=1).values         # strongest value per feature
        return self.fc(self.drop(summary))      # 3 scores per tweet

# for training, it cuts the training subset into batch of 64 in each epoch

def make_batches(id_lists, labels, batch_size=64, shuffle= False, seed=0):
    """Cut tweets into padded batches of (x,y) tensors"""
    # The order to go through the tweets: 0, 1, 2, ...
    order= list(range(len(id_lists)))
    if shuffle:
        random.Random(seed).shuffle(order)     # mix them up (repeatable with the seed)

    batches = []
    # 2. take 64 at a time: positions 0-63, 64-127, ...
    for start in range(0, len(order), batch_size):
        chosen = order[start:start + batch_size]

        # 3. pad every tweet in this batch to the longest one
        longest = max(len(id_lists[i]) for i in chosen)
        rows = []
        for i in chosen:
            ids = id_lists[i]
            rows.append(ids + [PAD] * (longest - len(ids)))

        # 4. turn into tensors
        x = torch.tensor(rows)                          # the tweets (word IDs)
        y = torch.tensor([labels[i] for i in chosen])   # the correct answers
        batches.append((x, y))
    return batches


def predict(model, batches, device):
    """Run the model on batches and return its answers (0/1/2), without learning."""
    model.eval()                        # testing mode (dropout off)
    preds = []
    with torch.no_grad():               # no learning here, which saves memory
        for x, y in batches:
            scores = model(x.to(device))
            preds.extend(scores.argmax(dim=1).tolist())   # biggest score = answer
    return preds


def train_model(model, train_ids, train_labels, val_ids, val_labels, seed, device,
                max_epochs=15, patience=2, batch_size=64, lr=1e-3):
    """Train with early stopping on val. Returns the best model and the epochs run."""
    loss_fn = nn.CrossEntropyLoss()                            # measures "how wrong"
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)   # adjusts the numbers
    val_batches = make_batches(val_ids, val_labels, batch_size)

    best_score = -1
    best_weights = None
    bad_epochs = 0

    for epoch in range(1, max_epochs + 1):
        # ---- learn from every training batch ----
        model.train()                   # training mode (dropout on)
        train_batches = make_batches(train_ids, train_labels, batch_size,
                                     shuffle=True, seed=seed + epoch)
        for x, y in train_batches:
            x, y = x.to(device), y.to(device)
            scores = model(x)                 # 1. guess
            loss = loss_fn(scores, y)         # 2. how wrong?
            optimizer.zero_grad()             # 3a. clear the old corrections
            loss.backward()                   # 3b. work out the corrections
            optimizer.step()                  # 3c. apply them

        # ---- check on validation ----
        val_pred = predict(model, val_batches, device)
        val_true = [config.LABELS[i] for i in val_labels]
        score = compute_metrices(val_true, [config.LABELS[i] for i in val_pred])["macro_f1"]
        print(f"   epoch {epoch}: loss={loss.item():.3f}  val macro-F1={score:.4f}")

        # ---- early stopping ----
        if score > best_score:              # new best: remember this version
            best_score = score
            best_weights = copy.deepcopy(model.state_dict())
            bad_epochs = 0
        else:                               # not better
            bad_epochs += 1
            if bad_epochs >= patience:
                print("   no improvement for", patience, "epochs -> stop")
                break

    model.load_state_dict(best_weights)     # go back to the best version
    return model, epoch