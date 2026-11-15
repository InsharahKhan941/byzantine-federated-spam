# Federated spam detection when some phones lie

I wanted to see what happens to federated learning when some of the participants cheat.

The setting: ten phones train one shared spam filter together. Nobody uploads their messages. Each phone only sends back a gradient, a list of numbers saying how the shared model should change, and a server combines the ten gradients into one update. The standard way to combine them is to average. The question is what happens when some phones send made-up gradients on purpose.

Everything here is a simulation on one laptop. The model is logistic regression written by hand in numpy, so the gradients are visible and can be tampered with. The data is the UCI SMS Spam Collection.

## The short version

- One lying phone out of ten is enough to ruin plain averaging. Spam F1 goes from 0.925 to 0.000.
- Robust rules (median, trimmed mean, Krum, Multi-Krum) survive the same attacks. Multi-Krum does best: 0.925 with no liars and 0.915 with two.
- That stops being true when phones hold very different messages. With an uneven split, Multi-Krum drops from 0.915 to 0.158 under the same attack. It kept throwing out an honest phone whose inbox was 99.5% spam and letting a liar in instead.

## Files

| File | What it does |
|---|---|
| `step1_centralized.py` | Plain training on one machine. The baseline. |
| `step2_federated.py` | Same model, split across 10 phones; the server averages their gradients. |
| `step3_attacks.py` | Some phones lie. Three kinds of attack. |
| `step4_defences.py` | Four alternatives to averaging, tested against each attack. |
| `step5_heterogeneity.py` | The same test with messages dealt unevenly across phones. |
| `trace.py` | Records which phones Multi-Krum keeps and drops in every round. |

Each file runs on its own. Later files repeat the code from earlier ones instead of importing it, so any one of them can be read top to bottom.

## Setup

- 3,876 training messages and 1,293 test messages after removing duplicates. 12.6% are spam.
- Each message becomes 2,000 TF-IDF features.
- 10 phones, 600 rounds, 32 messages per phone per round, learning rate 10.
- I report spam F1 rather than accuracy. Only 12.6% of messages are spam, so a model that never says "spam" still gets 87% accuracy. Its F1 is 0.

## Results

### Federating costs nothing when everyone is honest

Training on one machine reached spam F1 0.899. Splitting the same data across ten phones and averaging reached 0.925, slightly better, because each round now learns from 320 messages instead of 32.

### One liar breaks averaging

| Attack | Liars | Accuracy | Spam F1 |
|---|---|---|---|
| none | 0 | 0.982 | 0.925 |
| large value | 1 | 0.874 | 0.000 |
| sign flip | 1 | 0.126 | 0.224 |
| gaussian noise | 1 | 0.760 | 0.171 |

- **Large value:** the liar sends 1,000,000 for every number.
- **Sign flip:** the liar takes the honest phones' average, reverses it and multiplies it by 10. This is the attack Blanchard et al. (2017) used against averaging.
- **Gaussian noise:** random numbers. Closer to a broken phone than a clever attacker.

Adding a second and third liar changed nothing for the first two attacks. Averaging was already ruined by one.

The accuracy column is misleading here. 0.874 is exactly the share of normal messages in the test set: the model calls everything "not spam". Sign flip does the opposite, and 0.126 is the share of spam.

### Robust rules hold, at a price

Spam F1 with 2 liars out of 10, messages dealt evenly:

| Rule | No attack | Large value | Sign flip | Gaussian |
|---|---|---|---|---|
| Mean | 0.925 | 0.000 | 0.224 | 0.119 |
| Median | 0.793 | 0.628 | 0.614 | 0.800 |
| Trimmed mean | 0.881 | 0.786 | 0.749 | 0.905 |
| Krum | 0.880 | 0.888 | 0.888 | 0.872 |
| Multi-Krum | 0.925 | 0.915 | 0.915 | 0.922 |

The "no attack" column shows what each rule costs when nobody is lying. The median is worst. Most words only appear in a few phones' batches each round, so for most weights the middle value is zero and that word barely learns. Krum uses only one phone's gradient per round, so it learns from 32 messages instead of 320.

Multi-Krum scores each phone by how close it is to its nearest neighbours, drops the two worst, and averages the rest. With no liars it keeps everyone, which is why it matches the mean exactly.

### Uneven data breaks the best defence

Real inboxes differ. In step 5 the messages are dealt with a Dirichlet split (alpha 0.3), which gives each phone a very different share of spam and normal messages. Phone 4 ended up with 219 messages, 99.5% of them spam. Phone 6 got no spam at all. Phone 2 got 1,885 messages, about half the training set. Running the script prints the full list.

Spam F1, sign flip attack, 2 liars:

| Rule | Even, clean | Even, attacked | Uneven, clean | Uneven, attacked |
|---|---|---|---|---|
| Mean | 0.925 | 0.224 | 0.929 | 0.224 |
| Median | 0.793 | 0.614 | 0.654 | 0.000 |
| Trimmed mean | 0.881 | 0.749 | 0.914 | 0.507 |
| Krum | 0.880 | 0.888 | 0.886 | 0.832 |
| Multi-Krum | 0.925 | 0.915 | 0.929 | 0.158 |

Uneven data on its own is fine: with no liars the mean reaches 0.929. The damage comes from uneven data and liars together.

To see why Multi-Krum failed, `trace.py` logs which phones it keeps and drops in every round. With the even split, a liar got through in 7 of 600 rounds. With the uneven split, a liar got through in 296 of 600 rounds, and phone 4 was dropped 296 times.

Phone 4's gradient looked unusual because its inbox was unusual. Multi-Krum has no way to tell that apart from lying, so it dropped the honest phone with the most spam and kept a liar. Phone 7, also mostly spam, was dropped 80 times.

Krum held up better here (0.832) because it keeps only the single most central phone, which stayed honest. I wouldn't read too much into that from one run.

This matches what Guerraoui, Gupta and Pinot (2024) describe: when honest clients' data differs, a robust rule can't fully remove the attackers' effect, and the leftover error grows with how different the clients are.

## Limitations

- One random seed per experiment. Numbers shift a little between runs and between computers; my results differ slightly from a run on another machine. The direction of every result held, but a proper version would average several seeds.
- The attacker reads the honest gradients before choosing its own. That's the worst case used in the literature, not a realistic one. A real attacker could get close by computing its own honest gradient and flipping it.
- Logistic regression on TF-IDF, one dataset, and one way of making the split uneven.
- Each "phone" is a slice of one dataset on one machine. There's no real network, no delays and no phones dropping out.

## Next

- Run the same experiments on Roman Urdu scam messages I'm collecting, split by scam type instead of at random.
- Average results over several seeds.

## Run it

    pip install -r requirements.txt
    python step1_centralized.py

Each script runs in under a minute.

## References

- Blanchard, El Mhamdi, Guerraoui, Stainer. *Machine Learning with Adversaries: Byzantine Tolerant Gradient Descent.* NeurIPS 2017.
- Guerraoui, Gupta, Pinot. *Byzantine Machine Learning: A Primer.* ACM Computing Surveys 56(7), 2024.
- Almeida, Gómez Hidalgo, Yamakami. *SMS Spam Collection.* UCI Machine Learning Repository.
