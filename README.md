# Federated spam detection when some phones lie

I wanted to find out what happens to federated learning when some participants send malicious updates, and whether the usual defences still hold up when the honest participants have very different data.

Ten simulated phones train one shared spam filter. Each phone computes a gradient from its own messages, and a server combines the gradients to update the model. Everything runs on one laptop. I wrote logistic regression from scratch in NumPy and used the UCI SMS Spam Collection dataset. The TF-IDF features are built centrally before the data is split between phones, so this is a simulation, not a privacy-preserving system.

## The short version

- With even data, one attacker sending huge values was enough to take ordinary averaging from 0.925 spam F1 to 0.000.
- With even data (seed 0), Multi-Krum scored the highest F1 of the five aggregation rules I tested, under all three attacks.
- Over five seeds with the sign-flip attack, Multi-Krum averaged 0.922 F1 with even data but only 0.242 with uneven data. The uneven scores ranged from 0.000 to 0.826.
- In those same runs, the average number of rounds where at least one malicious update was selected went from 9.2 to 285 out of 600. A separate trace of seed 0 showed an honest phone whose messages were 99.5% spam being rejected 296 times.

## Files

- `step1_centralized.py`: a normal, centralized logistic regression baseline
- `step2_federated.py`: splits the data across 10 clients and averages their gradients
- `step3_attacks.py`: three Byzantine attacks against plain averaging
- `step4_defences.py`: five aggregation rules under the three attacks
- `step5_heterogeneity.py`: even vs uneven client data under the sign-flip attack
- `trace.py`: counts the rounds where a malicious update was selected, and how often each honest client was rejected
- `step6_multiseed.py`: repeats the Multi-Krum comparison over five seeds

Each script runs on its own. Later scripts copy the shared functions instead of importing them, so you can read any file from top to bottom.

## Setup

- After removing duplicate messages there are 3,876 training and 1,293 test messages, about 12.6% of them spam.
- The train/test split is stratified 75/25 with `random_state=0`. TF-IDF (2,000 features) is fitted on the training set only.
- 10 clients, 600 rounds, up to 32 messages per honest client per round, learning rate 10.
- I report spam F1 rather than accuracy. A model that calls every message normal already gets about 87% accuracy while catching no spam at all.
- Steps 1 to 5 and the trace use seed 0. Step 6 uses seeds 0 to 4, which change how the data is shared out between clients and which messages are sampled each round. The train/test split stays the same.

## Results

### 1. Baselines

With no attackers, federated averaging reached 0.9251 spam F1 (0.9822 accuracy) and the centralized model reached 0.8993 (0.9768 accuracy). That doesn't mean federated learning is better or free. Each federated round uses up to 320 messages (32 from each of 10 clients), while each centralized step uses 32, so the two aren't on equal terms.

### 2. Attacks on plain averaging

The three attacks:

- **Large value:** every coordinate of the malicious gradient is set to 1,000,000.
- **Sign flip:** the attacker sends the negative of the honest clients' average gradient, multiplied by 10. This assumes the attacker can see everyone's gradients, similar in spirit to the experiment in the original Krum paper.
- **Gaussian:** random noise with mean 0 and standard deviation 50.

With no attack, averaging scores 0.9251 spam F1. Spam F1 under attack:

| Attack | 1 attacker | 2 attackers | 3 attackers |
|---|---:|---:|---:|
| Large value | 0.0000 | 0.0000 | 0.0000 |
| Sign flip | 0.2239 | 0.2239 | 0.2239 |
| Gaussian | 0.1707 | 0.1193 | 0.1940 |

Large value left accuracy at 0.8739 in every case, which is what you get when the model calls every message normal. Sign flip left it at 0.1261, which matches calling every message spam. Under the Gaussian attack, accuracy went from 0.7595 to 0.7146 to 0.6659, but F1 didn't drop steadily as I added attackers.

### 3. Defences with even data

Spam F1, seed 0, two attackers in the attacked runs:

| Rule | No attack | Large value | Sign flip | Gaussian |
|---|---:|---:|---:|---:|
| Mean | 0.9251 | 0.0000 | 0.2239 | 0.1193 |
| Median | 0.7932 | 0.6275 | 0.6135 | 0.8000 |
| Trimmed mean | 0.8808 | 0.7857 | 0.7491 | 0.9049 |
| Krum | 0.8800 | 0.8882 | 0.8882 | 0.8716 |
| Multi-Krum | 0.9251 | 0.9150 | 0.9150 | 0.9221 |

Krum picks the one gradient with the smallest sum of squared distances to its `n-f-2` nearest neighbours. Multi-Krum uses the same scores but averages the best `n-f`, so here it averages eight gradients when there are two attackers and all ten when there are none. That's why it matches the mean with no attack. Trimmed mean always cuts at least one value from each end of every coordinate, even when `f=0`. I chose that on purpose.

### 4. Uneven data

Step 5 splits each label across clients using a Dirichlet distribution with alpha 0.3, so clients end up with different amounts of data and different spam ratios. In seed 0, client 4 had 219 messages (99.5% spam), client 7 had 19 (94.7% spam), client 6 had 40 (0% spam) and client 2 had 1,885 (7.9% spam).

Spam F1, seed 0, sign-flip attack with two attackers:

| Rule | Even clean | Even attacked | Uneven clean | Uneven attacked |
|---|---:|---:|---:|---:|
| Mean | 0.9251 | 0.2239 | 0.9288 | 0.2239 |
| Median | 0.7932 | 0.6135 | 0.6540 | 0.0000 |
| Trimmed mean | 0.8808 | 0.7491 | 0.9141 | 0.5068 |
| Krum | 0.8800 | 0.8882 | 0.8860 | 0.8322 |
| Multi-Krum | 0.9251 | 0.9150 | 0.9288 | 0.1582 |

Once the data was uneven, Multi-Krum fell from 0.9150 to 0.1582 under attack. Krum held up better in this run, but I didn't trace Krum's selections, so I can't say why.

### 5. Tracing Multi-Krum

To see what Multi-Krum was doing, I counted two things in seed 0 under the sign-flip attack:

- Rounds where at least one malicious update was selected: 7 of 600 with even data, and 296 of 600 with uneven data.
- How often each honest client was rejected in the uneven run: client 4 (99.5% spam) 296 times, and client 7 (94.7% spam) 80 times.

These are separate counters. They don't record which attacker was selected or in which round, so they can't show that an attacker was picked in place of client 4.

My takeaway is that when a rule scores gradients by how close they are to each other, an honest client with very unusual data can be hard to tell apart from an attacker. The trace doesn't show that rejecting any one client caused the whole F1 drop.

### 6. Five seeds

Seed 0 could have been a lucky or unlucky split, so I repeated Multi-Krum's four conditions over five seeds, with the same sign-flip attack and two attackers.

| Seed | Even clean F1 | Even attacked F1 | Uneven clean F1 | Uneven attacked F1 | Malicious rounds (even) | Malicious rounds (uneven) |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.925 | 0.915 | 0.929 | 0.158 | 7 | 296 |
| 1 | 0.929 | 0.922 | 0.937 | 0.000 | 16 | 235 |
| 2 | 0.925 | 0.918 | 0.914 | 0.826 | 11 | 311 |
| 3 | 0.932 | 0.925 | 0.937 | 0.228 | 7 | 285 |
| 4 | 0.929 | 0.932 | 0.935 | 0.000 | 5 | 298 |
| Mean | 0.928 | 0.922 | 0.931 | 0.242 | 9.2 | 285 |
| Min | 0.925 | 0.915 | 0.914 | 0.000 | 5 | 235 |
| Max | 0.932 | 0.932 | 0.937 | 0.826 | 16 | 311 |

F1 values are rounded the way the script prints them. "Malicious rounds" counts rounds where at least one malicious update was selected, not the total number of malicious updates.

For every seed, uneven data with attackers did worse than even data with attackers, but the size of the drop varied a lot. Seed 2 still reached 0.826 even though malicious updates were selected in 311 rounds, so how often attackers get through doesn't explain the final score on its own. Five runs show this isn't a one-seed fluke, but they don't prove it always happens.

## Limitations

- Only Multi-Krum with the sign-flip attack was run over five seeds. Everything else uses seed 0. Changing the seed changes both the client split and the mini-batches, and every run uses the same test set.
- The Dirichlet split mixes two things: different spam ratios and different dataset sizes. Every client's gradient gets equal weight, whatever its dataset size. If a client ends up with no data, it still sends a zero gradient that the aggregator can pick.
- The sign-flip attacker can see all the honest gradients. Attacking clients also stop contributing their real data, and I didn't run a control where those clients simply drop out.
- The aggregation rules are told the true number of attackers, which you wouldn't know in practice. This also means their settings change between clean and attacked runs.
- The reported results were produced on Windows. The same seed has given different results on another machine, and I haven't worked out exactly why. Pinning the versions helps, but it doesn't guarantee identical numbers.
- I kept the training length and learning rate fixed rather than tuning them. It's one dataset, one model and one skew setting, with no real network, device dropouts or communication costs.

## Next

- Separate label skew from dataset size, and add a control where clients just drop out.
- Try nearest-neighbour mixing and other existing methods on uneven data.
- Try Roman Urdu scam messages, and run more seeds and attack settings.

## Run it

Tested on Windows 64-bit with Python 3.14.3, NumPy 2.5.4, pandas 3.1.1, scikit-learn 1.9.1 and SciPy 1.18.1. Put `spam.csv` in the same folder as the scripts, and use the same Python to install the packages and run the scripts. On Windows, with the Python launcher:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe step1_centralized.py
.\.venv\Scripts\python.exe step2_federated.py
.\.venv\Scripts\python.exe step3_attacks.py
.\.venv\Scripts\python.exe step4_defences.py
.\.venv\Scripts\python.exe step5_heterogeneity.py
.\.venv\Scripts\python.exe trace.py
.\.venv\Scripts\python.exe step6_multiseed.py
```

## References

- Blanchard, El Mhamdi, Guerraoui, Stainer. *Machine Learning with Adversaries: Byzantine Tolerant Gradient Descent.* NeurIPS 2017.
- Guerraoui, Gupta, Pinot. *Byzantine Machine Learning: A Primer.* ACM Computing Surveys, 2024.
- Allouah et al. *Fixing by Mixing: A Recipe for Optimal Byzantine ML under Heterogeneity.* AISTATS 2023. (Related work, not implemented here.)
- Almeida, Gómez Hidalgo, Yamakami. *SMS Spam Collection.* UCI Machine Learning Repository.
