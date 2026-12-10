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

## Engineering

- **Checkpoints are saved every epoch** by writing a temp file and renaming it, so a disconnect mid-write never breaks the last good checkpoint. A `done.json` marks a finished stage, and re-running it does nothing unless you pass `--force`.
- **Results go straight to Google Drive.** The notebook skips evaluation stages that already have their metrics file.
- **The demo encoder is saved in fp16 (~22 MB)** so it fits under GitHub's 25 MB web upload limit. `app/requirements.txt` installs CPU-only PyTorch for Streamlit Cloud.
- **The demo ships synthetic sample images.** SOCOFing is for non-commercial research and shouldn't be re-uploaded publicly.
- **The Kaggle token is only read from the environment** (Colab secret) and passed to the Kaggle CLI subprocess. It's never printed or written to disk. An old-style `kaggle.json` pasted into the secret also works.
- **The notebook is generated** by `scripts/make_notebook.py`, so it never has saved outputs, and a test checks that it's valid.
