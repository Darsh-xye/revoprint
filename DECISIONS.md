# Design notes

Why things are the way they are. Several of these came out of small CPU experiments on synthetic data (80 people × 2 fingers). The absolute numbers from those runs mean nothing, but comparing versions against each other was useful.

## Data

**One identity = one finger.** Each finger (person + hand + finger name) counts as its own identity, so SOCOFing has 6,000 of them. Two fingers of the same person are different biometrics.

**Split by person, 70/10/20.** Splitting by image would put scans of the same finger in both train and test. Splitting by person also means no finger of a test person is ever seen in training, not even a sibling finger.

**Enrollment uses the real scan, probes use the altered ones.** This mirrors "register once, log in later". The catch is that SOCOFing's altered images are generated from the same scan, so accuracy comes out very optimistic. The rotation and partial-print tests are there partly to make up for this.

**112×112 grayscale.** The images are 96×103, padded to square with white and resized. The pretrained RGB weights of the first conv layer are summed into a single channel. That gives the same result as feeding the gray image three times, but is cheaper.

**Augmentation on the GPU.** Rotation (±20°), shifts, cut-out rectangles, contrast, blur and noise are all done on whole batches on the GPU. Colab only gives 2 CPU cores, so doing this in a normal DataLoader would leave the GPU waiting. Decoded images are cached as a uint8 `.npy` file.

**Synthetic test data uses SOCOFing's folder and file naming.** That way the smoke test runs the real loading code instead of a mock.

## Encoder

**ResNet-18 + ArcFace.** Settings: margin 0.3, scale 32, AdamW at 1e-3 (10× for the ArcFace head), one warm-up epoch then cosine decay, 40 epochs, batch 256, mixed precision. The margin is lower than the usual 0.5 because each finger only has about 9 images. Batch-hard triplet loss is available as a fallback (`encoder.loss: triplet`).

**Small encoder interface.** Training, evaluation and the demo only use `build_encoder()` and the embedding output, so a GNN or ViT encoder can be added later in one file.

## Protection network

This took three versions.

1. **Plain MLP on [embedding, key].** It mostly ignored the key. Two templates of the same finger with different keys still had a similarity of about 0.37, so they were linkable.
2. **Key gates on every hidden layer** (FiLM-style). The key now mattered: cross-key similarity dropped to about 0.04. But an attacker trained from scratch after training could still reconstruct the embedding (cosine 0.59). The adversarial training had only fooled the attacker it was trained alongside.
3. **Added a key-seeded orthogonal mixing step at the end.** This is three rounds of "flip signs based on the key, then Hadamard transform". Since it's orthogonal, it doesn't change similarities between templates made with the same key, so there's no accuracy cost. Without the key the output is spread almost uniformly. A fresh attacker without the key dropped to chance level. This is the version used. The template size is 256 because the fast Hadamard transform needs a power of two.

**Which attacker to train against.** The default attacker only sees templates, as in a database leak. I also tried training against an attacker that has the key and undoes the mixing step (assuming the algorithm itself is public):

| Trained against | Stolen-key EER | Fresh key-holding attacker (cosine) |
|---|---|---|
| attacker without key (default) | 4.5–5.0% | 0.88 |
| attacker with key, irreversibility weight 0.5 | 6.5% | 0.87 |
| attacker with key, irreversibility weight 2.0 | 11.2% | 0.75 |

(These are from the synthetic runs.) Defending against a key holder cost a lot of accuracy and barely helped. That makes sense: if a template has to match a finger when the key is known, someone with the key can learn to map it back. So the default targets the database-leak case, and the key-holder attack is always measured and reported. The flag `protection.attacker_uses_key` switches to the other trade-off.

**Losses.** Matching uses a smooth hinge (genuine above 0.6, impostor below 0.2), plus geometry preservation, unlinkability and irreversibility. The irreversibility weight ramps up over the first 5 epochs. Unlinkability and irreversibility use squared cosine, so a strongly negative similarity is also penalized; an attacker could otherwise just flip its sign.

**Training on cached embeddings.** Once the encoder is frozen, the protection network only needs embeddings, so they're computed once: the clean image plus 3 augmented views per training image. This stage then takes minutes. It runs in fp32 because the networks are small and fp16 hurt the squared-cosine terms. The cache rebuilds itself if the encoder changes.

**Two fresh random keys per batch.** Every sample in the batch uses the same key, so impostors are compared under the same key. Matching is therefore learned in the harder stolen-key setting.

**Learning rate decays to 10%, not zero.** With a full decay, the attacker caught up near the end of training.

## Keys

A key is a 63-bit seed from `secrets.randbits`. It's expanded by a seeded random generator into a unit 128-d vector. Revoking means drawing a new seed. In the demo the seed lives on the user's "token" and the server database only holds templates.

## Evaluation

**The main numbers use the stolen-key setting:** an impostor's probe is protected with the claimed user's key. The "own key" setting (each person uses their own key) is also reported, but it's optimistic because the keys alone separate users.

**BioHashing baseline.** 256 bits, key-seeded Gaussian projection with orthonormal rows, threshold at zero, Hamming similarity. It's tested in the same two settings.

**Irreversibility is measured with fresh attackers.** A new network is trained from scratch on templates of training fingers, then tested on test fingers. An attack counts as a success if the reconstruction would pass the unprotected system's threshold. Rank-1 checks whether the reconstruction is closer to its own finger than to every other enrolled finger. Rank-1 is there because the reconstruction cosine on its own can look high just because all embeddings share a common direction.

**D_sys with a noise floor.** With few samples, the histogram estimator reports values around 0.1 even for identical distributions. So the number of bins adapts to the sample count, and the report also shows D_sys after shuffling the labels, which is what "perfectly unlinkable" looks like at that sample size.

## Statistics

**Why bother.** Every system lands at about 0.01% EER on SOCOFing, and with 9,869 genuine comparisons one mistake is already 0.01%. Saying one system "beats" another from those numbers alone would be reading noise. So `src/analyze.py` puts an interval on everything and tests the differences.

**Bootstrap by finger, not by comparison.** A finger shows up in many genuine and impostor pairs, so the pairs aren't independent. Resampling single pairs would give intervals that are too narrow. Each resample draws test fingers with replacement and keeps all of their comparisons. A test checks that this gives wider intervals when the data really is clustered.

**Paired tests.** All three systems are scored on the same comparisons, so the comparison uses the same resample for both systems and looks at the distribution of the difference. The p-value is the two-sided share of resamples where the difference crosses zero, with 1/n_boot as the smallest value it can report.

**d′ alongside the EER.** d′ = |mean_g − mean_i| / sqrt((var_g + var_i) / 2). It's the standard decidability index from Daugman's iris work. It uses the whole score distribution, so it still separates systems that make almost no errors. It assumes roughly bell-shaped scores, which is fine for comparing systems but not something to read too much into on its own.

**Speed.** The scores are sorted once. Each resample is then just a vector of counts (how many times each item was drawn), and the FAR/FRR curves come from weighted cumulative sums. That's about 6 ms per resample for 210k scores, so 1,000 resamples for every number takes under two minutes on a CPU.

**Rule of three.** When a test set has zero errors, the 95% upper bound on the true error rate is about 3/n. The report states this, so a "0.000%" isn't read as "never fails".

## Choosing a threshold

The EER threshold treats both mistakes as equally bad, which they never are. `src/cost.py` computes the expected daily cost at every threshold from four numbers in `config.yaml`: logins per day, share of impostors, cost of a false accept, cost of a false reject. The numbers I picked (1M/day, 0.1%, 1,000, 2) are made up to be plausible for a consumer login, not taken from a real deployment, which is why the findings notebook sweeps the false-accept cost over five orders of magnitude instead of trusting one value.

One thing that surprised me: for RevoPrint the cheapest threshold (0.668) is looser than its EER threshold (0.704), not stricter. There are 999 real users for every impostor, so even at 500 times the cost per mistake, false accepts don't automatically dominate. For the raw embeddings it goes the other way (0.805 vs 0.743). The answer depends on the shape of each score distribution, which is the whole point of computing it instead of assuming it.

## Fairness

**People, not fingers or comparisons, are the unit.** All ten fingers of a person share skin type, ridge spacing and dryness, so they're correlated. The bootstrap draws people with replacement and recomputes every group on the same draw. That handles both kinds of comparison: hands and fingers are paired (the same people are in both groups), while gender is unpaired (different people).

**One threshold for everyone.** Fairness is measured at the deployed threshold, not at each group's own EER, because that's what users actually get. A group with a lower d′ has its genuine scores closer to the threshold, so it's the first to suffer when prints get worse.

**Holm correction.** Clean prints give 7 tests (more once the half-print scores are included). With 7 independent tests at p < 0.05, the chance of at least one false alarm is about 30%. Holm keeps it at 5%, and it's never less powerful than Bonferroni. It matters here: left vs right hand has p = 0.012 on its own but 0.06 after correction, so I don't report it as a finding.

**FRR is only tested when there are at least 10 rejections.** On clean prints almost nobody is rejected, and a test on a handful of events means nothing. FAR is reported but never tested, for the same reason.

**What can't be checked.** SOCOFing records gender, hand and finger, but not age or ethnicity, which are the attributes known to matter for fingerprints (older skin has worn ridges). Only 29 of the 120 test people are women, so the gender intervals are the widest.

## Calibration

**Cross-validation split by person.** Otherwise the calibrator sees other comparisons of the same finger in training, and the held-out numbers are optimistic.

**Cllr as the main metric.** It's the standard in forensic speaker and fingerprint comparison. It scores the likelihood ratios themselves, so it doesn't depend on how common impostors are. Cllr_min, from isotonic regression fitted on the data itself, splits the cost into a part that's the scores' fault and a part that's the calibration's fault.

**Why check the threshold out of sample.** The cost analysis picks the cheapest threshold and reports its cost on the same data. That's the classic mistake of tuning and evaluating on one set. Re-running the choice inside person-level cross-validation gave about 350 a day instead of 190, and showed that the threshold moves by ±0.06 between folds, because it's set by a few rare high-scoring impostors.

**Platt scaling in the tail.** Platt's ECE was tiny, yet its Bayes-rule threshold was far too loose. Average calibration metrics are dominated by the bulk of the scores, and a security threshold only cares about the extreme tail. I'd now always check calibration at the decision point, not just on average.

## Simulated logins and the A/B test

**Why simulate.** There's no production traffic for a research project. Rather than invent numbers, every login score is drawn from the real test comparisons of the finger that user is assigned. That keeps the most important real-world property: some people's fingers are just harder to read, and they fail again and again. The traffic pattern itself (logins per day, retries, impostor share, worn sensors) is made up and lives in `config.yaml`.

**Worn sensors** use the half-missing-print scores when those files are present. Otherwise they use a synthetic score penalty, and the report says which one was used.

**Per-user analysis.** Randomisation was by user, so the user is the unit. Treating every login as independent made the interval 1.7× too narrow here, which is the most common A/B testing mistake there is.

**CUPED.** It regresses each user's experiment-period metric on their own pre-period metric and subtracts the predictable part. That doesn't bias the effect, because the pre-period happened before treatment, but it removed 48% of the variance. It also corrected a small head start: by chance, the treatment group was already failing a bit more before the experiment.

**Power analysis before looking at the result.** It uses pre-period data only, including the week-1 to week-2 correlation that CUPED will exploit, as a real team would do before launching.

**Why the guardrail is offline.** At about 1 impostor success per 10,000 attempts, an online test would need millions of impostor sessions to see a doubling. So the impostor side of the decision comes from the 200,000 offline impostor comparisons, and the online test only measures what it can: the effect on real users.

**SQL.** The log lives in SQLite with a `sessions` view built from raw attempts. The analysis queries are plain files in `sql/` (window functions for lockout gaps and funnel shares, per-user aggregation for the A/B unit), so they can be read and run without the Python.

## Ablation study

`src/ablation.py` retrains the protector with parts removed, to check that each one earns its place:

| Variant | What changes |
|---|---|
| `concat` | key only appended to the input, no gating, no mixing (the first version I built) |
| `film` | key gates the hidden units, no mixing |
| `film_mix_no_adversary` | full architecture, but no attacker during training |
| `full` | the main model |

All four get the same shorter schedule (20 epochs) so they're comparable with each other, though not exactly with the 60-epoch main model. Each one is evaluated with the key stolen, for linkability, and against two fresh attackers (with and without the key). Variants checkpoint every epoch and finished ones are skipped, the same as the main training.

**What it showed.** Appending the key barely works (the keyless attacker still identifies 99.75% of fingers), gating helps (35%), and key mixing brings everything to chance. The adversarial loss made no measurable difference once mixing was in: the `full` and `film_mix_no_adversary` rows match within their intervals. Earlier in the project the attacker did matter, because it was what exposed that the FiLM-only version could be inverted (see "Protection network" above). So it was useful as a test during design, even though the final model doesn't depend on it. I kept it in training since it costs little, but the README credits the security to the mixing.

**MLflow.** Protection training and the ablation runs log parameters and per-epoch metrics to a SQLite database next to the checkpoints (`<out_dir>/mlflow.db`). I used SQLite instead of MLflow's file store because newer MLflow versions refuse the file store. The run id is saved in the checkpoint, so a resumed run keeps logging into the same MLflow run. If MLflow isn't installed or fails to start, training carries on without it.

## The API

- **The server never stores the key.** Enroll returns a `key_token` once and keeps only the protected template. If the database leaks, the attacker has templates but no keys; the evaluation's stolen-key setting covers the worse case where they get both. The web page keeps the key in the browser's localStorage, standing in for a phone keystore or a smart card.
- **Revoke and delete need finger + key.** Since the server can't check a key on its own (it doesn't have it), the only proof of identity is a successful match. Without this rule anyone who knew a user ID could revoke them. These checks count towards the lockout like a normal sign-in.
- **Lost key → admin revoke.** There's no "recover my key" route on purpose: any way for the server to give the key back is a way for an attacker to get it. An admin revokes, the user enrolls again.
- **Revoke deletes the template and bumps `key_version`.** Tests check that a template copied before the revoke stops matching after the re-enroll, and that the old key stops working.
- **Consent and erasure.** Biometric data is special-category data under GDPR, and laws like Illinois' BIPA need written consent. Enroll refuses without `consent=true` and records when it was given; delete removes the template, the account row and the attempt log. Attempt logs older than 90 days are purged at startup.
- **Image checks, not liveness.** `api/quality.py` rejects blank, tiny or ridge-less uploads so they don't become useless templates. Telling a real finger from a fake one needs the sensor, so that's out of scope.
- **Two abuse limits.** 60 requests a minute per IP (in memory, so per process) and 5 failed checks in 15 minutes per account, counted since the last success. Behind a hosting proxy, uvicorn has to be told to trust `X-Forwarded-For` (`FORWARDED_ALLOW_IPS`), or every request looks like it came from the proxy.
- **API keys compared in constant time** with `hmac.compare_digest`. An empty `REVOPRINT_API_KEYS` means open, which is right on localhost and logged as a warning at startup. The admin routes don't exist at all without an admin key.
- **Logs never contain keys, images or scores.** One JSON line per request with a request ID, route, status and time. The user ID is in the path, which is fine for an audit trail.
- **SQLite with versioned migrations.** `PRAGMA user_version` tracks the schema; a database from the first release (no consent column) upgrades in place, and a test covers that. `api.manage backup` uses SQLite's backup API, which is safe while the server is writing. Past one process I'd move to Postgres; the store is one small class.
- **Demo mode (`REVOPRINT_DEMO=1`) is for showing the project, not for real users.** It turns on the Breach Lab and a read-only view of the database (user IDs and the first numbers of each template; there are no keys to show). The lab's own users are named `lab-<id>-bank`, are deleted after two hours, and its "steal the database" route only returns that lab's row. `docker compose` turns demo mode on because that's how the project gets shown; the image itself defaults to off.
- **The lab shows the attack that works.** Replaying a stolen template matches before the revoke (score 1.0). Hiding that would make the demo look better and the system harder to trust; showing it is what gives the revoke step its meaning.
- **"Behind the scenes" describes each route's real SQL.** The page writes it from the route it called and the response it got (scores, key version), so it stays accurate as long as the routes don't change; the database view underneath shows the actual rows.
- **The web page is plain HTML/JS with no inline script**, so it can ship a strict Content-Security-Policy. User input is only ever set with `textContent`.
- **CPU-only image, non-root user.** One check is a ResNet-18 forward pass, about 10 ms on 4 CPU threads here. CI builds the image and runs enroll, verify, metrics and a backup against it on every push.

## Cloud

- **Azure Container Apps, not a VM or Kubernetes.** It runs a container image straight from a registry, gives HTTPS out of the box, and scales to zero, which keeps a demo inside the free monthly allowance. A VM would need patching and runs (and bills) all day; Kubernetes is a lot of machinery for one container. If this needed GPUs or many services, AKS would be the next step.
- **One image, built once.** GitHub Actions builds the image and pushes it to GitHub Container Registry; Azure pulls that exact image. What CI tested is what runs in the cloud, and the deploy script only points Azure at a tag.
- **A script with the Azure CLI rather than Bicep or Terraform.** It's short enough to read top to bottom, it's safe to re-run (it creates or updates), and the teardown is one line. Infrastructure-as-code would be the right call for a team; for one app the script is easier to explain.
- **The admin key goes in as a Container Apps secret** and is referenced from the environment variable (`secretref:`), so it's never in the image, the repo or the script output.
- **SQLite stays local to the container in the cloud.** It resets on restart, which is fine for a demo. SQLite over a network file share risks locking problems, so the durable option there is managed Postgres, not a mounted SQLite file.

## Engineering

- **Checkpoints are saved every epoch** by writing a temp file and renaming it, so a disconnect mid-write never breaks the last good checkpoint. A `done.json` marks a finished stage, and re-running it does nothing unless you pass `--force`.
- **Results go straight to Google Drive.** The notebook skips evaluation stages that already have their metrics file. Metrics files carry a schema number; when the evaluation starts saving something new (like the per-comparison metadata the error analysis needs), bumping it makes the notebook redo evaluation without retraining anything.
- **Score files are committed** (`results/scores/`, ~3 MB): one similarity score per comparison for the three main systems, plus which images each comparison used. Every number in `ANALYSIS.md` and the findings notebook can be recomputed from them without a GPU.
- **The demo encoder is saved in fp16 (~22 MB)** so it fits under GitHub's 25 MB web upload limit. `app/requirements.txt` installs CPU-only PyTorch for Streamlit Cloud.
- **The demo ships synthetic sample images.** SOCOFing is for non-commercial research and shouldn't be re-uploaded publicly.
- **The Kaggle token is only read from the environment** (Colab secret) and passed to the Kaggle CLI subprocess. It's never printed or written to disk. An old-style `kaggle.json` pasted into the secret also works.
- **The notebook is generated** by `scripts/make_notebook.py`, so it never has saved outputs, and a test checks that it's valid.
