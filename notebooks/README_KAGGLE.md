# Kaggle Training — Step-by-Step

**Main notebook: `CSE437_Full_Kaggle_Notebook.ipynb`** — the single, final, all-in-one notebook: it clones the project code, sets up all datasets, trains the Project 4 liveness models (LBP+SVM and CNN), runs the full evaluation (A1–A6) on Kaggle's GPU, and packs the results into one downloadable zip. Use this one.

How the datasets get there (the plan in the notebook):
- **CelebA-Spoof (FULL, 625,537 images)** — downloaded **by the notebook itself** inside Kaggle, part by part. You do nothing for this one.
- **LFW** and **LCC-FASD** — **you attach them with Kaggle's "Add Input"** (Step 3 below); the notebook auto-detects them under `/kaggle/input`. If LFW is missing, the notebook falls back to the official download; if LCC-FASD is missing, only the A4 test is skipped.
- Nothing is stored in your Google Drive.

The older `kaggle_train_liveness.ipynb` is kept as a reference/backup — it is superseded by the full notebook above.

> ⚠️ Before you start: the project must be **pushed to GitHub first** (`github.com/resad680/cse437-face-verification-liveness`), because the notebook clones it from there. If it is not pushed yet, the clone cell will stop and tell you — the alternative (upload the project zip as a Kaggle Dataset and set `PROJECT_DIR`) is explained in the notebook.

## Steps

1. **Upload the notebook**
   - Go to [kaggle.com](https://www.kaggle.com) → **Create → New Notebook** → **File → Upload Notebook** → choose **`CSE437_Full_Kaggle_Notebook.ipynb`**.
   - (Or: **File → Import Notebook** and pick the same file.)

2. **Set the notebook settings** (right-hand sidebar in the editor)
   - **Accelerator: GPU T4** (required — do not run the CNN on CPU)
   - **Internet: ON** (required — the notebook downloads code and datasets)

3. **Add the two Kaggle datasets** (sidebar → **+ Add Data**)
   - Search **`lfw`** → add a Labeled Faces in the Wild dataset (optional but recommended — otherwise the notebook downloads LFW from the official UMass site instead).
   - Search **`lcc-fasd`** → add **`faber24/lcc-fasd`** (needed for the A4 cross-dataset test; without it only that one task is skipped).
   - CelebA-Spoof needs **no** Add Data step — the notebook downloads the **FULL dataset (all 625,537 images)** by itself, **part by part**: each part zip is downloaded, extracted, processed into resized face crops, then deleted, so Kaggle's disk never has to hold the ~80 GB original (see the notebook's CelebA-Spoof section).

4. **Run everything — expect 2–3 sessions**
   - Click **Run All**, or better **Save Version → Save & Run All** so the outputs (including the training checkpoint) are kept after the session ends.
   - Full-data CNN training (ResNet18) is long and will usually **not finish in one Kaggle session**. That is expected: a checkpoint is saved after every epoch, and the next session resumes from it — for the next session, **Add Data → Notebook Output** and add the previous version's output before Run All.
   - ⚠️ Full-data training **exceeds the brief's 1.5 GPU-hour liveness budget** (user decision, 2026-12-04). Note the actual GPU hours each session takes — they must be reported honestly in the report.

5. **Download the results**
   - Open the **Output** panel → download **`cse437_project4_outputs.zip`** from `/kaggle/working/outputs/`.
   - The zip contains: `models/liveness_svm.pkl`, `models/liveness_cnn.pt`, `models/checkpoint_last.pt` (the CNN resume checkpoint — keep it until training is fully done), `results/*.json` (the A1–A6 numbers), and the split lists + `SHA256SUMS.txt`.

6. **Put the files back into the local project**
   - Model files (`.pkl`, `.pt`) → project **`models/`** folder — the local webcam demo loads them from there.
   - Result JSONs → project **`results/`** folder — these exact numbers go into the report.
   - Split lists → keep in **`data/splits/`**.
   - Note: model files are **git-ignored by design** (large binaries don't belong in git). If they must be shared, attach the outputs zip to a **GitHub Release** instead of committing it.

## If something goes wrong

The notebook's last section (**Troubleshooting**) covers, in plain language: no GPU selected, Internet off, repo not pushed yet, Hugging Face download quota, missing `val_list.txt`, and the LCC-FASD Add Data step.
