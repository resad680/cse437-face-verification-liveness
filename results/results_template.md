# Results (fill ONLY from `evaluate.py` JSON outputs — never type numbers by hand, C8/C10)

Hardware used: _CPU/GPU model, RAM, OS_
Date of run: _YYYY-MM-DD_ · Config hash / git commit: _fill in_
CelebA-Spoof protocol: _FULL dataset (all 625,537 images, official/full subject-disjoint lists) — train/test list sizes actually used: _fill in_
GPU hours actually used for liveness training: _fill in — full-data training exceeds the brief's 1.5 GPU-hour budget; report the real number, do not claim the budget was met_
Classical SVM training sample: _stratified cap actually used (config max_train_samples = 60,000); CNN trained on the full training list; both evaluated on the full test list_

## Verification — LFW View 2 (A1)
| Setting | Accuracy (mean ± std) | TAR @ FAR=1% | Threshold(s) |
|---|---|---|---|
| Aligned (F2 on) | | | |
| No-align ablation | | | |

## Open-set identification (A2)
| Gallery size | Known probes | Unknown probes | DIR @ 1% false-alarm |
|---|---|---|---|
| | | | |

## Attribute slices (A5)
| Slice | Accuracy | # pairs | Gap vs overall (pp) | Analysis if > 3 pp |
|---|---|---|---|---|
| Eyeglasses | | | | |
| Hat | | | | |
| Harsh lighting | | | | |

## Liveness / PAD (A3 intra, A4 cross-dataset)
| Dataset | Method | APCER | BPCER | ACER |
|---|---|---|---|---|
| CelebA-Spoof (intra) | LBP+SVM | | | |
| CelebA-Spoof (intra) | CNN | | | |
| CelebA-Spoof (intra) | Fusion | | | |
| LCC-FASD (cross, no fine-tune) | LBP+SVM | | | |
| LCC-FASD (cross, no fine-tune) | CNN | | | |
| LCC-FASD (cross, no fine-tune) | Fusion | | | |

Per spoof type (CelebA-Spoof): _paste the per_spoof_type table from the JSON_

## Ablations (C6)
| Ablation | Metric | With | Without / single | Delta |
|---|---|---|---|---|
| Alignment on/off | LFW accuracy | | | |
| Fusion vs single cue (SVM) | CelebA ACER | | | |
| Fusion vs single cue (CNN) | CelebA ACER | | | |

## Latency (C9 / A6) — from scripts/benchmark.py
| Hardware | Detector | Mean (ms) | p95 (ms) | FPS @640×480 |
|---|---|---|---|---|
| | | | | |

## Gap analysis (required if any A-threshold is missed, C8)
_For each missed threshold: observed value, likely cause, what was tried._
