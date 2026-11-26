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


def attack_large_value(G, byz, rng):
    G[byz] = 1e6
    return G


def attack_sign_flip(G, byz, rng):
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


def agg_mean(G, f):
    return G.mean(axis=0)


def agg_median(G, f):
    return np.median(G, axis=0)


def agg_trimmed_mean(G, f):
    n = len(G)
    k = max(f, 1)
    if 2 * k >= n:
        k = (n - 1) // 2
    S = np.sort(G, axis=0)
    return S[k:n - k].mean(axis=0)


def _krum_scores(G, f):
    n = len(G)
    keep = max(1, n - f - 2)
    sq = ((G[:, None, :] - G[None, :, :]) ** 2).sum(axis=2)
    np.fill_diagonal(sq, np.inf)
    return np.sort(sq, axis=1)[:, :keep].sum(axis=1)


def agg_krum(G, f):
    return G[int(np.argmin(_krum_scores(G, f)))]


def agg_multi_krum(G, f):
    n = len(G)
    q = max(1, n - f)
    best = np.argsort(_krum_scores(G, f))[:q]
    return G[best].mean(axis=0)


AGGREGATORS = {
    "mean": agg_mean,
    "median": agg_median,
    "trimmed mean": agg_trimmed_mean,
    "krum": agg_krum,
    "multi-krum": agg_multi_krum,
}

N_CLIENTS = 10
ROUNDS = 600
LR = 10.0
BATCH = 32


def even_split(y, rng):
    return np.array_split(rng.permutation(len(y)), N_CLIENTS)


def skewed_split(y, rng, alpha=0.3):
    shards = [[] for _ in range(N_CLIENTS)]
    for label in [0, 1]:
        idx = rng.permutation(np.where(y == label)[0])
        shares = rng.dirichlet([alpha] * N_CLIENTS)
        cuts = (np.cumsum(shares) * len(idx)).astype(int)[:-1]
        for c, part in enumerate(np.split(idx, cuts)):
            shards[c].extend(part)
    return [np.array(s, dtype=int) for s in shards]


SPLITS = {"even": even_split, "skewed": skewed_split}


SEEDS = [0, 1, 2, 3, 4]
N_BYZ = 2


def run_multikrum(split, n_byzantine, seed):
    rng = np.random.default_rng(seed)
    shards = SPLITS[split](y_tr, rng)
    byz = np.arange(n_byzantine)
    honest = np.arange(n_byzantine, N_CLIENTS)
    keep = N_CLIENTS - n_byzantine

    w = np.zeros(X_tr.shape[1] + 1)
    liar_rounds = 0

    for t in range(ROUNDS):
        G = np.zeros((N_CLIENTS, len(w)))

        for c in honest:
            shard = shards[c]
            if len(shard) == 0:
                continue
            batch = rng.choice(shard, size=min(BATCH, len(shard)), replace=False)
            G[c] = gradient(w, X_tr[batch], y_tr[batch])

        if n_byzantine > 0:
            G = attack_sign_flip(G, byz, rng)

        chosen = np.argsort(_krum_scores(G, n_byzantine))[:keep]
        if any(b in chosen for b in byz):
            liar_rounds += 1

        w = w - LR * G[chosen].mean(axis=0)

        if not np.all(np.isfinite(w)):
            return 0.0, liar_rounds

    _, f1 = evaluate(w, X_te, y_te)
    return f1, liar_rounds


print(f"Multi-Krum, sign flip attack, {N_BYZ} of {N_CLIENTS} clients malicious, {ROUNDS} rounds\n")
print(f"{'seed':>4}  {'even':>7}  {'even':>9}  {'uneven':>7}  {'uneven':>9}  {'liar rounds':>11}  {'liar rounds':>11}")
print(f"{'':>4}  {'clean':>7}  {'attacked':>9}  {'clean':>7}  {'attacked':>9}  {'(even)':>11}  {'(uneven)':>11}")
print("-" * 79)

rows = []
for seed in SEEDS:
    even_clean, _ = run_multikrum("even", 0, seed)
    even_att, liars_even = run_multikrum("even", N_BYZ, seed)
    uneven_clean, _ = run_multikrum("skewed", 0, seed)
    uneven_att, liars_uneven = run_multikrum("skewed", N_BYZ, seed)
    rows.append([even_clean, even_att, uneven_clean, uneven_att, liars_even, liars_uneven])
    print(f"{seed:>4}  {even_clean:>7.3f}  {even_att:>9.3f}  {uneven_clean:>7.3f}  {uneven_att:>9.3f}"
          f"  {liars_even:>11d}  {liars_uneven:>11d}")

r = np.array(rows)
print("-" * 79)
for label, fn in [("mean", np.mean), ("min", np.min), ("max", np.max)]:
    v = fn(r, axis=0)
    print(f"{label:>4}  {v[0]:>7.3f}  {v[1]:>9.3f}  {v[2]:>7.3f}  {v[3]:>9.3f}  {v[4]:>11.0f}  {v[5]:>11.0f}")