import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split

df = pd.read_csv("spam.csv", encoding="latin-1")[["v1", "v2"]]
df.columns = ["label", "text"]
df = df.drop_duplicates(subset="text")

y = (df.label == "spam").astype(int).to_numpy()
texts = df.text.to_numpy()

texts_tr, texts_te, y_tr, y_te = train_test_split(
    texts, y, test_size=0.25, random_state=0, stratify=y
)

vec = TfidfVectorizer(max_features=2000, sublinear_tf=True, min_df=2)
X_tr = vec.fit_transform(texts_tr).toarray()
X_te = vec.transform(texts_te).toarray()


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def add_bias(X):
    return np.hstack([X, np.ones((X.shape[0], 1))])


def gradient(w, X, y):
    Xb = add_bias(X)
    p = sigmoid(Xb @ w)
    return Xb.T @ (p - y) / len(y)


def evaluate(w, X, y):
    pred = (sigmoid(add_bias(X) @ w) >= 0.5).astype(int)
    tp = ((pred == 1) & (y == 1)).sum()
    fp = ((pred == 1) & (y == 0)).sum()
    fn = ((pred == 0) & (y == 1)).sum()
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return (pred == y).mean(), f1


N_CLIENTS = 10
ROUNDS = 600
LR = 10.0
BATCH = 32

rng = np.random.default_rng(0)

shards = np.array_split(rng.permutation(len(y_tr)), N_CLIENTS)

print(f"{N_CLIENTS} clients")
for i, s in enumerate(shards):
    print(f"  client {i}: {len(s):4d} messages, {y_tr[s].mean():.1%} spam")

w = np.zeros(X_tr.shape[1] + 1)

for t in range(ROUNDS):
    G = np.zeros((N_CLIENTS, len(w)))

    for c in range(N_CLIENTS):
        shard = shards[c]
        batch = rng.choice(shard, size=min(BATCH, len(shard)), replace=False)
        G[c] = gradient(w, X_tr[batch], y_tr[batch])

    update = G.mean(axis=0)
    w = w - LR * update

    if (t + 1) % 100 == 0:
        acc, f1 = evaluate(w, X_te, y_te)
        print(f"round {t+1:4d}   accuracy {acc:.4f}   spam F1 {f1:.4f}")