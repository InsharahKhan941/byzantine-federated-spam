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


def attack_large_value(G, byz):
    G[byz] = 1e6
    return G


def attack_sign_flip(G, byz):
    honest = np.delete(np.arange(len(G)), byz)
    G[byz] = -10.0 * G[honest].mean(axis=0)
    return G


def attack_gaussian(G, byz, rng):
    G[byz] = rng.normal(0, 50.0, size=(len(byz), G.shape[1]))
    return G


ATTACKS = {
    "none": None,
    "large value": attack_large_value,
    "sign flip": attack_sign_flip,
    "gaussian": attack_gaussian,
}

N_CLIENTS = 10
ROUNDS = 600
LR = 10.0
BATCH = 32


def train(n_byzantine=0, attack="none", seed=0):
    rng = np.random.default_rng(seed)
    shards = np.array_split(rng.permutation(len(y_tr)), N_CLIENTS)

    byz = np.arange(n_byzantine)
    honest = np.arange(n_byzantine, N_CLIENTS)
    atk = ATTACKS[attack]

    w = np.zeros(X_tr.shape[1] + 1)

    for t in range(ROUNDS):
        G = np.zeros((N_CLIENTS, len(w)))

        for c in honest:
            shard = shards[c]
            batch = rng.choice(shard, size=min(BATCH, len(shard)), replace=False)
            G[c] = gradient(w, X_tr[batch], y_tr[batch])

        if n_byzantine > 0 and atk is not None:
            G = atk(G, byz, rng) if attack == "gaussian" else atk(G, byz)

        update = G.mean(axis=0)
        w = w - LR * update

        if not np.all(np.isfinite(w)):
            return 0.0, 0.0

    return evaluate(w, X_te, y_te)


print(f"{'attack':<14} {'f':>2}  {'accuracy':>9} {'spam F1':>8}")
print("-" * 38)
for attack in ATTACKS:
    for f in ([0] if attack == "none" else [1, 2, 3]):
        acc, f1 = train(n_byzantine=f, attack=attack)
        print(f"{attack:<14} {f:>2}  {acc:>9.4f} {f1:>8.4f}")