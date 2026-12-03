# Report Outline — CSE437 Project 4 (C12)

**Format:** IEEE conference style, 6–8 pages, two columns.
**Title:** *Face Verification with Presentation-Attack Detection: ArcFace
Verification, Classical and Deep Liveness Cues, and Cross-Dataset Evaluation*

> Rule for every number in this report: it must come from `evaluate.py`
> output on the test split (C8/C10). Training/validation numbers are never
> reported as test results. Missed thresholds get an honest gap analysis.

## 1. Introduction — problem and industry context (~0.75 page)
- Biometric attendance (factories, offices, universities) and selfie eKYC in
  mobile financial services; presentation attacks (print, replay) as the threat.
- Why both tasks are needed together; why cross-dataset generalisation is the
  real test for PAD.
- Contributions: (i) full kiosk pipeline, (ii) classical-vs-deep comparison at
  detection and liveness stages, (iii) cross-dataset PAD evaluation, (iv)
  privacy-by-design embedding storage.

## 2. Related work (≥ 5 references, ~1 page)
1. Deng, J., Guo, J., Xue, N., & Zafeiriou, S. (2019). *ArcFace: Additive
   Angular Margin Loss for Deep Face Recognition.* CVPR 2019.
2. Huang, G. B., Ramesh, M., Berg, T., & Learned-Miller, E. (2007).
   *Labeled Faces in the Wild: A Database for Studying Face Recognition in
   Unconstrained Environments.* UMass Tech. Report 07-49. (LFW + View 2 protocol.)
3. Zhang, Y., et al. (2020). *CelebA-Spoof: Large-Scale Face Anti-Spoofing
   Dataset with Rich Annotations.* ECCV 2020.
4. Schroff, F., Kalenichenko, D., & Philbin, J. (2015). *FaceNet: A Unified
   Embedding for Face Recognition and Clustering.* CVPR 2015.
   — or — Parkhi, O. M., Vedaldi, A., & Zisserman, A. (2015). *Deep Face
   Recognition.* BMVC 2015.
5. Wu, S., et al. (2023). *YuNet: A Tiny Millisecond-level Face Detector*
   (and/or Deng, J., et al. (2020). *RetinaFace: Single-Shot Multi-Level Face
   Localisation in the Wild.* CVPR 2020) — detector background.
6. Ojala, T., Pietikäinen, M., & Mäenpää, T. (2002). *Multiresolution
   Gray-Scale and Rotation Invariant Texture Classification with Local Binary
   Patterns.* IEEE TPAMI 24(7). — LBP background.
7. Kumar, N., et al. (2009). *Attribute and Simile Classifiers for Face
   Verification.* ICCV 2009. — LFW attributes file used for A5 slices.
8. ISO/IEC 30107-3 — PAD metrics (APCER/BPCER/ACER) definitions.

## 3. Datasets and protocol (~1 page)
- LFW: View 2 (6,000 pairs, 10 folds; threshold by 9-fold cross-validation),
  open-set protocol exactly as defined in the brief (gallery / known /
  unknown), attributes file for slices.
- CelebA-Spoof: official intra lists; subject-disjoint subset sizes; spoof
  types, illumination/environment labels.
- LCC-FASD: cross-dataset only, no fine-tuning; why that is the honest test.
- Split lists + SHA-256 hashes committed before tuning (C4); licences (C2).

## 4. Method (~1.5 pages)
- F1 Detection: Haar cascade (classical baseline, C5) vs YuNet; comparison
  protocol (detection rate + FPS on the same images).
- F2 Alignment: 5-point similarity transform to the ArcFace template.
- F3 Verification: ArcFace (`buffalo_l`) embeddings, cosine similarity,
  fold-cross-validated thresholds; open-set rank-1 + rejection.
- F4 PAD: (a) LBP histograms in HSV+YCbCr + SVM; (b) fine-tuned
  MobileNetV3-Small (transfer learning, early stopping on validation ACER,
  ≤ 1.5 GPU-h); optional FFT moiré cue; weighted score-level fusion.
- F5 Kiosk: pipeline order (liveness before verification), encrypted
  embedding store (Fernet), attendance CSV (ID + timestamp + scores only),
  delete-my-data.

## 5. Results (~1.5 pages)
- Tables from `results/results_template.md`: LFW accuracy + TAR@FAR (A1),
  open-set DIR (A2), PAD intra per spoof type (A3), cross-dataset (A4),
  attribute slices (A5), latency mean/p95 + FPS with exact hardware (A6/C9).
- Gap analysis for any missed threshold (C8) — observed vs target, cause.

## 6. Ablations (C6, ~0.5 page)
| Ablation | How to run | Metric |
|---|---|---|
| Alignment on vs off | `evaluate.py --task lfw` vs `--no-align` | LFW accuracy / TAR |
| Fusion vs single cue | `evaluate.py --task celeba` vs `--fusion single --cue ...` | ACER (intra + cross) |
| (optional) Detector Haar vs YuNet | `scripts/compare_detectors.py` | Detection rate / FPS |

## 7. Error analysis (C7, ~0.5 page)
- Select **10 failure cases** from the evaluation outputs (verification false
  accepts/rejects + PAD errors), show them as small figures **in the report
  only** (never in the repo), grouped by cause, one proposed fix per group:
  1. Occlusion / accessories (glasses, hat) — _fix: …_
  2. Harsh lighting / low resolution — _fix: …_
  3. High-quality spoofs (which spoof type dominates APCER?) — _fix: …_
  4. Cross-dataset domain shift on LCC-FASD — _fix: …_
  5. Detection failures feeding the pipeline — _fix: …_
  _(Replace group labels with the causes actually observed.)_

## 8. Ethics and licences (~0.25 page)
- Datasets and model licences; non-commercial research terms; no dataset
  images in the public repo; webcam demo on consenting team members only;
  encrypted embeddings, data deletion, minimal logging (C14).

## 9. Limitations (~0.25 page)
- PAD generalisation gap; single-frame passive liveness (no challenge-response);
  threshold for open-set FAR estimated from probe distribution unless a
  separate validation split is used; CPU latency depends on hardware;
  CelebA-Spoof subset vs full dataset.

## 10. Conclusion (~0.25 page)

## References
As listed in §2 (IEEE numbered style).

## Appendix A — AI-usage log (C13)
| Date | Tool | What was delegated | What failed / was wrong | What the team verified or changed |
|---|---|---|---|---|
| _fill_ | _coding agent / LLM_ | Initial scaffolding of modules, tests and docs from the project brief | _fill in honestly_ | _e.g. ran pytest, checked metric definitions against ISO 30107-3, read every file before the viva_ |

Every team member must be able to explain any line of the submitted code at
the viva (C13) — use this log to record what you personally re-checked.

## Appendix B — Reproducibility checklist (C10)
- [ ] `pip install -r requirements.txt` on a clean machine
- [ ] `python scripts/download_data.py --dataset all --make-splits`
- [ ] `python train_liveness.py --model both`
- [ ] `python evaluate.py --task all` reproduces every report number
- [ ] `python demo/app.py` runs the live viva change (enrol two LFW
      identities; unseen spoof images) without retraining
