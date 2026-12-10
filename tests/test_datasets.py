import torch

from src.datasets import (PKSampler, Record, enrollment_protocol, parse_filename, partial_print,
                          random_augment, rotate, scan_socofing, split_by_subject)
from src.synthetic import generate_synthetic_socofing


def test_parse_socofing_filenames():
    real = parse_filename("100__M_Left_index_finger.BMP")
    assert real["sid"] == "100" and real["hand"] == "Left" and real["finger"] == "index"
    assert real["alt"] is None
    alt = parse_filename("7__F_Right_little_finger_Zcut.BMP")
    assert alt["alt"] == "Zcut" and alt["gender"] == "F"
    assert parse_filename("Thumbs.db") is None


def test_scan_and_split_by_subject(tmp_path):
    generate_synthetic_socofing(tmp_path, n_subjects=10, fingers_per_subject=2)
    recs = scan_socofing(tmp_path, ["Altered-Easy", "Altered-Hard"])
    assert len(recs) == 10 * 2 * (1 + 3 + 3)
    splits = split_by_subject(recs, {"train": 0.6, "val": 0.2, "test": 0.2}, seed=0)
    subj = {k: {r.subject for r in v} for k, v in splits.items()}
    assert not (subj["train"] & subj["test"]) and not (subj["train"] & subj["val"])
    assert not (subj["val"] & subj["test"])
    assert sum(len(v) for v in splits.values()) == len(recs)
    # no identity crosses splits either
    ids = {k: {r.identity for r in v} for k, v in splits.items()}
    assert not (ids["train"] & ids["test"])


def test_augment_shapes_and_range():
    x = torch.rand(8, 1, 32, 32)
    cfg = {"rotation_deg": 20, "translate_frac": 0.1, "occlusion_prob": 1.0,
           "occlusion_max_frac": 0.4, "contrast_range": [0.7, 1.3], "brightness": 0.1,
           "blur_prob": 0.5, "noise_std": 0.05}
    y = random_augment(x, cfg)
    assert y.shape == x.shape and y.min() >= 0 and y.max() <= 1


def test_rotate_zero_is_identity_and_partial_fraction():
    x = torch.rand(4, 1, 20, 20)
    assert torch.allclose(rotate(x, 0.0), x, atol=1e-4)
    p = partial_print(torch.zeros(4, 1, 20, 20), keep_frac=0.5, generator=torch.Generator().manual_seed(0))
    # half of every image must be blanked (set to white = 1)
    assert torch.allclose(p.mean(dim=(1, 2, 3)), torch.full((4,), 0.5))


def test_enrollment_protocol_prefers_real():
    class DS:  # minimal stand-in for FingerprintSet
        labels = torch.tensor([0, 0, 0, 1, 1])
        is_real = torch.tensor([False, True, False, False, True])
        num_classes = 2

        def __len__(self):
            return 5
    enroll, probe = enrollment_protocol(DS())
    assert enroll.tolist() == [1, 4]
    assert sorted(probe.tolist()) == [0, 2, 3]


def test_pk_sampler():
    labels = torch.arange(10).repeat_interleave(3)
    idx = PKSampler(labels, p=4, k=2, seed=0).sample()
    assert len(idx) == 8
    lab = labels[idx].view(4, 2)
    assert (lab[:, 0] == lab[:, 1]).all() and len(set(lab[:, 0].tolist())) == 4


def test_record_is_real():
    assert Record("x", 1, "1_Left_index", "Real", "Real").is_real
