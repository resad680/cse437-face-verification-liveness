# CSE437 Project 4 — Face Verification with Presentation-Attack (Liveness) Detection

**Course:** CSE437 Computer Vision · **University:** Daffodil International University · **Section:** 64_G
**Project:** 4 of the CSE437 Course Project Briefs (Fall 2026)

## Problem and industry context

Biometric attendance in factories, offices and universities, and selfie-based
eKYC in mobile financial services, are both attacked by *presentation attacks*:
printed photos and replayed screens held up to the camera. A face module for
an attendance / eKYC kiosk must therefore do two things at once:

1. **Verify or identify** a face — and reject people who are not enrolled (open-set).
2. **Reject spoof presentations** (presentation-attack detection, PAD / "liveness").

Detectors that look good on one dataset often fail on another, so this project
is evaluated on public benchmarks **including a cross-dataset test**
(train liveness on CelebA-Spoof, test unchanged on LCC-FASD).

## Pipeline

```mermaid
flowchart LR
    A[Image / webcam frame] --> B[F1 Detection<br/>Haar vs YuNet]
    B --> C[F2 Alignment<br/>5-point similarity warp to 112x112]
    C --> D[F4 Liveness / PAD]
    D --> D1[Classical: LBP in HSV+YCbCr + SVM]
    D --> D2[CNN: fine-tuned ResNet18]
    D --> D3[FFT moire cue - optional]
    D1 --> E[Score-level fusion<br/>weights in config]
    D2 --> E
    D3 --> E
    E -->|live| F[F3 Verification<br/>ArcFace embedding + cosine]
    E -->|spoof| X[Reject: presentation attack]
    F -->|match| G[Attendance CSV<br/>ID + timestamp + scores]
    F -->|no match| Y[Reject: unknown person]
```

Text version: `image → detect → align → {LBP+SVM, CNN, FFT} → fused liveness
score → (if live) ArcFace embedding → cosine match against the encrypted
gallery → attendance log`.

## Datasets (C2)

| Dataset | Use | URL | Licence / terms | Downloaded |
|---|---|---|---|---|
| LFW (13,233 images, 5,749 people) | Verification: View 2 protocol (6,000 pairs, 10 folds) + open-set protocol defined in the brief; attribute slices via the Kumar et al. attributes file | https://vis-www.cs.umass.edu/lfw/ | Research use (see LFW page) | _fill in download date_ |
| CelebA-Spoof (625,537 images, 10,177 subjects) | Liveness training + intra-dataset test on the **FULL dataset** (all images, official lists, subject-disjoint) — user decision 2026-12-04, not the brief's allowed 30k/10k subset | https://github.com/Davidzhangyuanhan/CelebA-Spoof | Non-commercial research use only | _fill in download date_ |
| LCC-FASD | Cross-dataset liveness test ONLY (no fine-tuning) | https://www.kaggle.com/datasets/faber24/lcc-fasd | Kaggle dataset terms | _fill in download date_ |

**Splits & protocol (C4).** LFW View 2 official 10 folds; thresholds are
chosen by cross-validation on the other 9 folds, never on the test fold.
CelebA-Spoof uses the official intra-dataset lists (or full, seeded,
subject-disjoint lists covering **all** images, built by
`scripts/download_data.py --make-splits --full`). On Kaggle the full dataset
is fetched **part by part** (download → extract → resize/centre-crop faces
to the training size → delete the part), so the ~80 GB original never has
to fit on disk at once; see `notebooks/README_KAGGLE.md`. Full-data CNN
training is expected to span 2–3 Kaggle sessions (per-epoch checkpoints +
`--resume`) and **exceeds the brief's 1.5 GPU-hour liveness budget** — the
actual GPU hours used are reported honestly in the report. The classical
LBP+SVM baseline is the one exception to full-data training: an SVC does
not scale to 625k samples, so it trains on a stratified capped sample
(config `classical.max_train_samples`, 60,000) and is still evaluated on
the full test list.
The exact split lists used and their SHA-256 hashes are committed under
`data/splits/` (`SHA256SUMS.txt`) — the images themselves are never committed.

**Privacy rule (brief constraint + C14).** No dataset face images are stored
in this repository (see `.gitignore`). The webcam demo uses **consenting team
members only**, processes frames in-session, and stores only encrypted
embeddings; the attendance log contains only ID, timestamp and scores.

## Setup

```bash
pip install -r requirements.txt
python scripts/download_models.py            # YuNet detector weights
python scripts/download_data.py --dataset all --make-splits --full
```

## The three commands (C10)

```bash
# Train (liveness: classical SVM and/or CNN fine-tune on the FULL CelebA-Spoof
# set; --resume continues the CNN from models/checkpoint_last.pt after a
# Kaggle session ends. Full-data training exceeds the brief's 1.5 GPU-hour
# budget — actual GPU hours are reported in the report.)
python train_liveness.py --model both --resume

# Evaluate (LFW View 2 + open-set + CelebA-Spoof intra + LCC-FASD cross-dataset)
python evaluate.py --task all

# Demo (Gradio kiosk: webcam/image -> detection -> liveness -> verification)
python demo/app.py
```

All paths, thresholds and model parameters live in `configs/config.yaml`
(no hard-coded paths or thresholds in code). Fixed seed: 42.

### Demo feedback (sound + visual)

The kiosk demo announces every outcome visually and audibly
(`src/visualize.py`, `src/feedback.py`; settings in the `feedback:` section
of `configs/config.yaml`):

| Outcome | Box / banner colour | Sound cue |
|---|---|---|
| Face detected / scanning | Blue | Single soft short ding — a person stepping up is announced once; it does not repeat while they stand in front (cooldown, reset when the face leaves) |
| Verified (liveness pass + identity match) | Green | Pleasant ascending two-tone |
| Spoof / presentation attack rejected | Red | Low alert buzzer |
| Live but unknown (not enrolled) | Amber | Distinct descending warning |
| No face in frame | Grey (with a face-guide oval) | Soft prompt tone |

The annotated frame also draws liveness and match score bars. Sound cues
are generated programmatically as small WAV files (no external audio
assets) and can be **toggled off** with the "Sound on/off" checkbox in the
demo UI (default: on, from `feedback.sound_enabled`).

## Useful extras

```bash
python scripts/compare_detectors.py --folder data/lfw/lfw-deepfunneled   # F1 Haar vs YuNet
python scripts/benchmark.py                                              # C9 latency: mean + p95, FPS @640x480
python evaluate.py --task lfw --no-align                                 # F2 ablation: alignment off
python evaluate.py --task celeba --fusion single --cue classical_svm     # ablation: fusion vs single cue
python scripts/manage_embeddings.py enroll --id alice --image alice.jpg  # enrol (encrypted)
python scripts/manage_embeddings.py delete --id alice                    # delete my data
pytest tests/                                                            # unit / smoke tests
```

## Acceptance criteria (from the brief — measured on the test split)

| ID | Criterion | Status |
|---|---|---|
| A1 | LFW View 2 accuracy ≥ 99.0%, TAR ≥ 97% @ FAR = 1% | _to be measured — run `evaluate.py --task lfw`_ |
| A2 | Open-set DIR ≥ 90% @ 1% false-alarm rate | _to be measured_ |
| A3 | CelebA-Spoof intra: APCER ≤ 5% and BPCER ≤ 5%, per spoof type | _to be measured_ |
| A4 | LCC-FASD cross-dataset ACER ≤ 30% (no fine-tuning), drop analysed | _to be measured_ |
| A5 | Per-attribute slices (eyeglasses / hat / harsh lighting); gaps > 3 pp analysed | _to be measured_ |
| A6 | Full pipeline ≥ 10 FPS @ 640×480 on a laptop CPU | _to be measured — `scripts/benchmark.py`_ |

No result is claimed in this README until it has been produced by
`evaluate.py` on the real test split (C8). Fill `results/results_template.md`
from the JSON outputs of the evaluation script.

## Repository layout

```
configs/config.yaml        all paths / thresholds / parameters (C10)
scripts/download_data.py   dataset fetch + split lists + SHA-256 hashes (C4)
scripts/download_models.py YuNet weights
scripts/compare_detectors.py  F1 Haar vs YuNet comparison
scripts/benchmark.py       C9 latency benchmark
scripts/manage_embeddings.py  enrol / verify / delete-my-data CLI (F5)
src/detection.py           F1 Haar + YuNet detectors
src/alignment.py           F2 5-point similarity alignment (+ ablation)
src/verification.py        F3 ArcFace wrapper, LFW 10-fold, open-set, slices
src/lbp_features.py        F4a LBP (HSV+YCbCr) features + FFT moire cue
src/liveness.py            F4a SVM model + score fusion
src/liveness_cnn.py        F4b MobileNetV3/ResNet18 fine-tune
src/metrics.py             APCER/BPCER/ACER, TAR@FAR, open-set DIR
src/embedding_store.py     F5 Fernet-encrypted embedding store
src/pipeline.py            F5 end-to-end kiosk pipeline + attendance log
src/feedback.py            generated sound cues + repeat cooldown
src/visualize.py           annotated frame: coloured box, banner, score bars
demo/app.py                Gradio demo
train_liveness.py          THE train command
evaluate.py                THE evaluate command
report/report_outline.md   IEEE report structure (C12) + AI-usage log (C13)
tests/                     pytest unit/smoke tests
```

## Ethics and licences

Only the listed public datasets and pretrained models whose licences permit
academic use are used; no web-scraped faces. CelebA-Spoof is non-commercial
research only; InsightFace's `buffalo_l` models are used for academic
purposes only. See `LICENSE` and the report's ethics section. Face data is
used only within the stated protocols; nobody outside them is identified (C14).

## Report

See `report/report_outline.md` for the 6–8 page IEEE structure, the ablation
table template, the error-analysis plan (10 failure cases grouped by cause),
and the AI-usage log appendix (C13).
