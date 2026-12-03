#!/usr/bin/env python3
"""F5 kiosk demo (Gradio): detection -> liveness -> verification.

THE demo command (C10):  python demo/app.py

- Upload an image or use the webcam (consenting team members only).
- The pipeline checks liveness first; spoofs never reach verification.
- Verified attendances are appended to the attendance CSV (ID + timestamp +
  scores only) and can be downloaded from the UI.
- Enrolment stores only an encrypted embedding; "Delete my data" removes it.
- Feedback: the result frame is annotated (coloured box, status banner,
  score bars) and a short sound cue plays for each outcome — success /
  spoof / unknown / no-face / face-detected (see ``configs/config.yaml``
  ``feedback:`` section; sound can be toggled off in the UI).

Heavy models load lazily: if the YuNet weights, ArcFace, or a trained
liveness model are missing, the app says exactly what to run instead of
crashing.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import load_config  # noqa: E402
from src.feedback import SoundCooldown, cue_for_status, get_cue_path  # noqa: E402
from src.visualize import STATUS_COLORS_BGR, annotate_frame, status_text  # noqa: E402

CFG = load_config()
_pipeline = None
_store = None

_FEEDBACK = CFG.get("feedback", {}) or {}
_VISUAL = _FEEDBACK.get("visual", {}) or {}
_SOUND_DEFAULT = bool(_FEEDBACK.get("sound_enabled", True))
_cooldown = SoundCooldown(cooldown_seconds=float(_FEEDBACK.get("cooldown_seconds", 3.0)))


def _get_pipeline():
    global _pipeline, _store
    if _pipeline is not None:
        return _pipeline
    import cv2  # noqa: F401  (fail early with a clear dependency message)

    from src.embedding_store import EncryptedEmbeddingStore
    from src.liveness import ClassicalLivenessSVM
    from src.pipeline import KioskPipeline
    from src.verification import ArcFaceEmbedder

    svm_file = Path(CFG["liveness"]["classical"]["model_file"])
    svm = ClassicalLivenessSVM.load(svm_file) if svm_file.exists() else None
    cnn = None
    cnn_file = Path(CFG["liveness"]["cnn"]["model_file"])
    if cnn_file.exists():
        from src.liveness_cnn import CNNLivePredictor
        cnn = CNNLivePredictor(cnn_file, CFG["liveness"]["cnn"]["backbone"],
                               CFG["liveness"]["cnn"]["image_size"])
    _store = EncryptedEmbeddingStore(CFG["paths"]["embedding_store"], create_key=True)
    _pipeline = KioskPipeline(CFG, embedder=ArcFaceEmbedder(CFG["verification"]["model_name"]),
                              svm=svm, cnn=cnn, store=_store)
    return _pipeline


def _status_html(result: dict) -> str:
    """Big coloured status banner as HTML for the Gradio UI."""
    status = str(result.get("status") or "no_face")
    b, g, r = STATUS_COLORS_BGR.get(status, STATUS_COLORS_BGR["no_face"])
    hex_color = f"#{r:02x}{g:02x}{b:02x}"
    text = status_text(status, result.get("person_id"))
    return (f'<div style="background:{hex_color};color:white;padding:14px 18px;'
            f'border-radius:8px;font-size:22px;font-weight:700;text-align:center">'
            f"{text}</div>")


def _cue_audio_path(result: dict, sound_on: bool) -> str | None:
    """WAV path for this result's cue, or None if muted / in cooldown."""
    # The UI checkbox defaults to the config's sound_enabled value and is
    # the runtime control: unchecked (or a missing value) means silent.
    if not sound_on:
        return None
    status = str(result.get("status") or "no_face")
    cue = cue_for_status(status)
    if status == "no_face":
        _cooldown.note_face_lost()  # next face in frame is announced again
    if cue in ("face_detected", "no_face") and not _cooldown.should_play(cue):
        return None
    path = get_cue_path(cue, _FEEDBACK.get("cache_dir", "data_private/cue_sounds"),
                        volume=float(_FEEDBACK.get("volume", 0.5)))
    return str(path)


def process_image(image_rgb, sound_on: bool = True):
    """Gradio handler: image is an RGB numpy array (upload or webcam).

    Returns ``(annotated_image_rgb, status_html, details_text, cue_audio)``.
    """
    if image_rgb is None:
        empty = {"status": "no_face"}
        return None, _status_html(empty), "No image supplied.", None
    import cv2

    pipe = _get_pipeline()
    frame_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    result = pipe.process_bgr(frame_bgr)
    if result["status"] == "verified":
        pipe.log_attendance(result, CFG["paths"]["attendance_csv"])

    annotated_bgr = annotate_frame(
        frame_bgr,
        box=result.get("face_box") if _VISUAL.get("show_box", True) else None,
        status=result["status"],
        person_id=result.get("person_id"),
        liveness_score=result.get("liveness_score"),
        verification_score=result.get("verification_score"),
        show_banner=bool(_VISUAL.get("show_banner", True)),
        show_scores=bool(_VISUAL.get("show_score_bars", True)),
        show_guide=bool(_VISUAL.get("show_guide_oval", True)),
    )
    annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

    lines = [f"Status: {result['status']}"]
    if result.get("liveness_score") is not None:
        lines.append(f"Liveness score: {result['liveness_score']:.3f} "
                     f"(cues: {result.get('liveness_cues')})")
    if result.get("person_id"):
        lines.append(f"Identity: {result['person_id']} "
                     f"(similarity {result['verification_score']:.3f}) — attendance logged.")
    return annotated_rgb, _status_html(result), "\n".join(lines), _cue_audio_path(result, sound_on)


def enroll(person_id: str, image_rgb):
    if not person_id or image_rgb is None:
        return "Give an ID and an image (consenting team members only)."
    import cv2

    pipe = _get_pipeline()
    faces = pipe.detect(cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR))
    if not faces:
        return "No face detected."
    box = max(faces, key=lambda f: f.w * f.h)
    aligned = pipe.aligned_face(cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR), box)
    _store.enroll(person_id, pipe.embedder.embed(aligned))
    return f"Enrolled '{person_id}' — only an encrypted embedding was stored."


def delete_data(person_id: str):
    _get_pipeline()
    return "Deleted." if _store.delete(person_id) else f"No data stored for '{person_id}'."


def build_app():
    import gradio as gr

    with gr.Blocks(title="CSE437 Project 4 — Face Verification + Liveness Kiosk") as app:
        gr.Markdown("# Face Verification with Liveness Detection — Kiosk Demo\n"
                    "Detection → liveness (PAD) → verification. Webcam images are "
                    "processed in-session and never stored.")
        with gr.Tab("Verify / Attendance"):
            img = gr.Image(sources=["webcam", "upload"], label="Face image")
            sound_on = gr.Checkbox(label="Sound on/off", value=_SOUND_DEFAULT,
                                   info="Play a sound cue for each result")
            annotated = gr.Image(label="Annotated result")
            status_out = gr.HTML(label="Status")
            out = gr.Textbox(label="Result")
            audio_out = gr.Audio(label="Sound cue", autoplay=True)
            gr.Button("Run pipeline").click(
                process_image, [img, sound_on], [annotated, status_out, out, audio_out])
            gr.File(label="Attendance CSV", value=CFG["paths"]["attendance_csv"]
                    if Path(CFG["paths"]["attendance_csv"]).exists() else None)
        with gr.Tab("Enrol"):
            pid = gr.Textbox(label="Person ID")
            eimg = gr.Image(sources=["webcam", "upload"], label="Enrolment image")
            eout = gr.Textbox(label="Result")
            gr.Button("Enrol").click(enroll, [pid, eimg], eout)
        with gr.Tab("Delete my data"):
            did = gr.Textbox(label="Person ID")
            dout = gr.Textbox(label="Result")
            gr.Button("Delete my data").click(delete_data, did, dout)
    return app


if __name__ == "__main__":
    try:
        build_app().launch()
    except ImportError as exc:
        raise SystemExit(f"Missing dependency ({exc}). Run: pip install -r requirements.txt") from exc
