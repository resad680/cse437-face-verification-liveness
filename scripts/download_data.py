#!/usr/bin/env python3
"""Dataset download / preparation (C2, C4).

- LFW: fetched from the official UMass page (deepfunneled images + pairs.txt).
- CelebA-Spoof: MANUAL step — it is distributed via a Google-Drive form for
  non-commercial research use; this script prints the exact instructions and
  the expected folder layout, then can build subject-disjoint subset lists.
- LCC-FASD: MANUAL/Kaggle step — cross-dataset test only, never trained on.

Split lists are written to data/splits/ together with a SHA-256 hash file so
the exact lists used for every reported number are committed (C4), while the
images themselves are never committed (C14).

Usage:
  python scripts/download_data.py --dataset lfw
  python scripts/download_data.py --dataset celeba-spoof   # instructions + list building
  python scripts/download_data.py --dataset lcc-fasd        # instructions
  python scripts/download_data.py --make-splits             # (re)build split lists + hashes
"""
from __future__ import annotations

import argparse
import hashlib
import random
import sys
import tarfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

LFW_BASE = "https://vis-www.cs.umass.edu/lfw/"
CELEBA_TRAIN_TARGET = 30_000
CELEBA_TEST_TARGET = 10_000


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def download_lfw(data_root: Path) -> None:
    lfw_dir = data_root / "lfw"
    lfw_dir.mkdir(parents=True, exist_ok=True)
    archive = lfw_dir / "lfw-deepfunneled.tgz"
    if not (lfw_dir / "lfw-deepfunneled").exists():
        print(f"Downloading {LFW_BASE}lfw-deepfunneled.tgz ...")
        urllib.request.urlretrieve(LFW_BASE + "lfw-deepfunneled.tgz", archive)
        print("Extracting ...")
        with tarfile.open(archive) as tar:
            tar.extractall(lfw_dir)
        archive.unlink()
    pairs = lfw_dir / "pairs.txt"
    if not pairs.exists():
        urllib.request.urlretrieve(LFW_BASE + "pairs.txt", pairs)
    print(f"LFW ready under {lfw_dir}. Also download lfw_attributes.txt from the "
          f"attributes link on {LFW_BASE} into {lfw_dir} for the A5 slice report.")


def celeba_instructions(data_root: Path) -> None:
    print(
        "CelebA-Spoof is distributed for NON-COMMERCIAL RESEARCH use only and\n"
        "cannot be auto-downloaded. Steps:\n"
        "  1. Open https://github.com/Davidzhangyuanhan/CelebA-Spoof and follow\n"
        "     the dataset request (Google Drive form) instructions.\n"
        "  2. Extract so the layout is:\n"
        f"       {data_root}/celeba_spoof/CelebA_Spoof_/CelebA_Spoof_/...\n"
        "     with the official intra-dataset protocol lists in the release.\n"
        "  3. Copy/rename the official train/test lists to\n"
        f"       {data_root}/celeba_spoof/train_list.txt and test_list.txt\n"
        "     (line format: <relative_path> <label 1=live,0=spoof> [spoof_type])\n"
        "     or run with --make-splits --full to build full subject-disjoint lists.")


def lcc_instructions(data_root: Path) -> None:
    print(
        "LCC-FASD (cross-dataset test ONLY — never fine-tune on it, A4):\n"
        "  Option A (Kaggle CLI):  kaggle datasets download -d faber24/lcc-fasd\n"
        "  Option B: download manually from\n"
        "     https://www.kaggle.com/datasets/faber24/lcc-fasd\n"
        f"  Extract under {data_root}/lcc_fasd/ with live/ and spoof/ subfolders\n"
        "  (or a list file lcc_list.txt in the same line format as CelebA-Spoof).")


def _subject_of(rel_path: str) -> str:
    """CelebA-Spoof paths encode the subject as the first folder component."""
    return rel_path.split("/")[0]


def build_celeba_subset_lists(data_root: Path, seed: int = 42,
                              full: bool = False) -> list[Path]:
    """Build subject-disjoint train/test lists from a full image listing.

    Expects every image under data/celeba_spoof/images/ named/located so the
    first path component is the subject ID. Subjects are shuffled with the
    fixed seed and assigned wholly to train or test (no subject leakage).

    Default: the brief's allowed subset caps (30,000 train / 10,000 test).
    With ``full=True`` (user decision, 2026-12-04) there is NO cap: every
    image is used — test subjects are drawn until the test side reaches
    ~20% of all images, the remaining subjects form the train list. When the
    official release lists are available, prefer those over these built
    lists (they are the protocol of record); these built lists are the
    full-data fallback and are still subject-disjoint.
    """
    img_root = data_root / "celeba_spoof" / "images"
    if not img_root.exists():
        print(f"[skip] {img_root} not found — download CelebA-Spoof first (see above).")
        return []
    # Labels: folder name containing 'live' => 1 else 0 (documented local convention;
    # if you use the official protocol lists instead, skip --make-splits).
    samples: list[tuple[str, str, int]] = []
    for p in sorted(img_root.rglob("*.jpg")):
        rel = str(p.relative_to(data_root / "celeba_spoof"))
        label = 1 if "live" in p.parent.name.lower() else 0
        samples.append((_subject_of(str(p.relative_to(img_root))), rel, label))
    if full:
        train_target = test_target = len(samples)
        test_goal = max(1, round(0.20 * len(samples)))
    else:
        train_target, test_target = CELEBA_TRAIN_TARGET, CELEBA_TEST_TARGET
        test_goal = CELEBA_TEST_TARGET
    subjects = sorted({s for s, _, _ in samples})
    rng = random.Random(seed)
    rng.shuffle(subjects)
    test_subjects: set[str] = set()
    test_count = 0
    for s in subjects:
        if test_count >= test_goal:
            break
        test_subjects.add(s)
        test_count += sum(1 for x in samples if x[0] == s)
    train = [x for x in samples if x[0] not in test_subjects][:train_target]
    test = [x for x in samples if x[0] in test_subjects][:test_target]
    out_dir = data_root / "celeba_spoof"
    written = []
    for name, rows in (("train_list.txt", train), ("test_list.txt", test)):
        path = out_dir / name
        path.write_text("".join(f"{rel} {label}\n" for _, rel, label in rows), encoding="utf-8")
        written.append(path)
    return written


def write_split_hashes(list_files: list[Path], splits_dir: Path) -> Path:
    splits_dir.mkdir(parents=True, exist_ok=True)
    lines = []
    for f in list_files:
        digest = sha256_of(f)
        lines.append(f"{digest}  {f.name}")
        # Commit a copy of the list itself (names only, no images) under data/splits/
        (splits_dir / f.name).write_bytes(f.read_bytes())
    hash_file = splits_dir / "SHA256SUMS.txt"
    hash_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return hash_file


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", choices=["lfw", "celeba-spoof", "lcc-fasd", "all"])
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--make-splits", action="store_true",
                    help="Build subject-disjoint CelebA-Spoof lists and split hashes (C4).")
    ap.add_argument("--full", action="store_true",
                    help="With --make-splits: build FULL lists (all images, no "
                         "30k/10k subset cap; ~20%% of images on the test side).")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    data_root = (ROOT / args.data_root) if not Path(args.data_root).is_absolute() else Path(args.data_root)

    if args.dataset in ("lfw", "all"):
        download_lfw(data_root)
    if args.dataset in ("celeba-spoof", "all"):
        celeba_instructions(data_root)
    if args.dataset in ("lcc-fasd", "all"):
        lcc_instructions(data_root)
    if args.make_splits:
        lists = build_celeba_subset_lists(data_root, seed=args.seed, full=args.full)
        pairs = data_root / "lfw" / "pairs.txt"
        if pairs.exists():
            lists.append(pairs)
        if lists:
            hf = write_split_hashes(lists, data_root / "splits")
            print(f"Split lists + hashes written: {hf}")
    if not args.dataset and not args.make_splits:
        ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
