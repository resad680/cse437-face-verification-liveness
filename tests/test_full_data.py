"""Full-data support: stratified SVM cap, uncapped full split lists, config."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from train_liveness import stratified_cap  # noqa: E402


def test_stratified_cap_keeps_all_when_under_cap():
    paths = [f"p{i}" for i in range(10)]
    labels = [1, 0] * 5
    types = ["live" if l == 1 else "photo" for l in labels]
    assert stratified_cap(paths, labels, types, cap=60000) == list(range(10))
    assert stratified_cap(paths, labels, types, cap=None) == list(range(10))


def test_stratified_cap_respects_cap_and_mix():
    n = 1000
    paths = [f"p{i}" for i in range(n)]
    labels = [1] * 250 + [0] * 750
    types = ["live"] * 250 + ["photo"] * 375 + ["phone"] * 375
    idx = stratified_cap(paths, labels, types, cap=100, seed=42)
    assert len(idx) == 100
    assert idx == sorted(idx)
    chosen_labels = [labels[i] for i in idx]
    # Proportional stratification: ~25 live / ~75 spoof, both spoof types present.
    assert 15 <= sum(chosen_labels) <= 35
    assert {types[i] for i in idx} == {"live", "photo", "phone"}
    # Deterministic for the fixed seed.
    assert stratified_cap(paths, labels, types, cap=100, seed=42) == idx


def test_full_split_lists_use_every_image(tmp_path):
    import download_data as dd

    img_root = tmp_path / "celeba_spoof" / "images"
    total = 0
    for subj in range(10):
        for label_name in ("live", "spoof"):
            d = img_root / f"subj{subj:02d}" / label_name
            d.mkdir(parents=True)
            for k in range(5):
                (d / f"{label_name}_{k}.jpg").write_bytes(b"x")
                total += 1
    written = dd.build_celeba_subset_lists(tmp_path, seed=42, full=True)
    assert {p.name for p in written} == {"train_list.txt", "test_list.txt"}
    rows = []
    subjects_by_list = {}
    for name in ("train_list.txt", "test_list.txt"):
        lines = (tmp_path / "celeba_spoof" / name).read_text().splitlines()
        rows += lines
        subjects_by_list[name] = {ln.split()[0].split("/")[1] for ln in lines}
    assert len(rows) == total  # FULL: no image dropped by a cap
    # Subject-disjoint: no subject on both sides.
    assert not (subjects_by_list["train_list.txt"] & subjects_by_list["test_list.txt"])


def test_config_full_data_settings():
    from src.config import load_config

    cfg = load_config()
    cnn = cfg["liveness"]["cnn"]
    assert cnn["train_subset"] is None and cnn["test_subset"] is None  # FULL
    assert cnn["backbone"] == "resnet18"
    assert cnn["mixed_precision"] is True
    assert cnn["augmentation"] is True
    assert cnn["class_balance"] is True
    assert cfg["liveness"]["classical"]["max_train_samples"] == 60000


def test_list_dataset_augment_flag_and_parsing(tmp_path):
    from src.liveness_cnn import ListDataset

    (tmp_path / "a.jpg").write_bytes(b"x")
    (tmp_path / "b.jpg").write_bytes(b"x")
    list_file = tmp_path / "list.txt"
    list_file.write_text("a.jpg 1\nb.jpg 0 photo\n", encoding="utf-8")
    ds = ListDataset(tmp_path, list_file, image_size=224, augment=True)
    assert len(ds) == 2 and ds.augment is True
    ds_eval = ListDataset(tmp_path, list_file)
    assert ds_eval.augment is False  # evaluation stays deterministic
