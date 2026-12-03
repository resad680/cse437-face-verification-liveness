"""Visual feedback for the kiosk demo (F5 enhancement).

Draws the pipeline outcome onto a frame with OpenCV:

* a corner-bracket bounding box and label, coloured by status,
* a solid status banner across the top of the frame,
* liveness / verification score bars, and
* a face-guide oval for the idle / no-face view.

Colours (shown here as names; stored internally as OpenCV BGR):

==========  ==================================================
status      colour
==========  ==================================================
detected / scanning / live   blue
verified                     green
spoof (presentation attack)  red
unknown (not enrolled)       amber
no face                      grey
==========  ==================================================

All drawing functions return a *copy*; the input frame is never modified
and the output shape always equals the input shape.
"""
from __future__ import annotations

from typing import Any

import numpy as np

# Canonical status -> BGR colour.
STATUS_COLORS_BGR: dict[str, tuple[int, int, int]] = {
    "detected": (255, 128, 0),    # blue
    "scanning": (255, 128, 0),    # blue
    "live": (255, 128, 0),        # blue (detected, checks still running/passed, not yet identified)
    "verified": (60, 180, 60),    # green
    "spoof": (40, 40, 220),       # red
    "spoof_rejected": (40, 40, 220),
    "unknown": (0, 165, 255),     # amber / orange
    "unknown_rejected": (0, 165, 255),
    "no_face": (140, 140, 140),   # grey
}

_STATUS_TEXT: dict[str, str] = {
    "detected": "FACE DETECTED - SCANNING",
    "scanning": "SCANNING...",
    "live": "LIVE FACE - CHECKING IDENTITY",
    "verified": "VERIFIED",
    "spoof": "SPOOF DETECTED - REJECTED",
    "spoof_rejected": "SPOOF DETECTED - REJECTED",
    "unknown": "UNKNOWN PERSON - REJECTED",
    "unknown_rejected": "UNKNOWN PERSON - REJECTED",
    "no_face": "NO FACE - PLEASE FACE THE CAMERA",
}

_WHITE = (255, 255, 255)
_DARK = (30, 30, 30)


def _cv2():
    try:
        import cv2
        return cv2
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("OpenCV is required: pip install -r requirements.txt") from exc


def status_color(status: str | None) -> tuple[int, int, int]:
    """BGR colour for a pipeline status string (grey if unrecognised)."""
    return STATUS_COLORS_BGR.get(str(status or "no_face"), STATUS_COLORS_BGR["no_face"])


def status_text(status: str | None, person_id: str | None = None) -> str:
    """Banner text for a status, including the person ID when verified."""
    text = _STATUS_TEXT.get(str(status or "no_face"), str(status or "NO FACE").upper())
    if person_id:
        text = f"{text}: {person_id}"
    return text


def _box_xywh(box: Any) -> tuple[int, int, int, int] | None:
    """Accept a FaceBox, a dict, or an (x, y, w, h) sequence; return ints or None."""
    if box is None:
        return None
    if isinstance(box, dict):
        try:
            return int(box["x"]), int(box["y"]), int(box["w"]), int(box["h"])
        except (KeyError, TypeError, ValueError):
            return None
    if all(hasattr(box, attr) for attr in ("x", "y", "w", "h")):
        return int(box.x), int(box.y), int(box.w), int(box.h)
    try:
        x, y, w, h = box  # type: ignore[misc]
        return int(x), int(y), int(w), int(h)
    except (TypeError, ValueError):
        return None


def _draw_corner_brackets(img, x: int, y: int, w: int, h: int,
                          color: tuple[int, int, int], thickness: int = 3) -> None:
    cv2 = _cv2()
    arm = max(10, min(28, w // 4, h // 4))
    corners = [
        ((x, y), (x + arm, y), (x, y + arm)),                    # top-left
        ((x + w, y), (x + w - arm, y), (x + w, y + arm)),        # top-right
        ((x, y + h), (x + arm, y + h), (x, y + h - arm)),        # bottom-left
        ((x + w, y + h), (x + w - arm, y + h), (x + w, y + h - arm)),  # bottom-right
    ]
    for corner, end_a, end_b in corners:
        cv2.line(img, corner, end_a, color, thickness)
        cv2.line(img, corner, end_b, color, thickness)


def _draw_score_bar(img, x: int, y: int, width: int, label: str,
                    score: float | None, color: tuple[int, int, int]) -> None:
    cv2 = _cv2()
    bar_h = 12
    cv2.putText(img, label, (x, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, _WHITE, 1, cv2.LINE_AA)
    cv2.rectangle(img, (x, y), (x + width, y + bar_h), _DARK, -1)
    cv2.rectangle(img, (x, y), (x + width, y + bar_h), _WHITE, 1)
    if score is not None:
        filled = int(width * float(np.clip(score, 0.0, 1.0)))
        if filled > 0:
            cv2.rectangle(img, (x, y), (x + filled, y + bar_h), color, -1)
        cv2.putText(img, f"{float(score):.2f}", (x + width + 8, y + bar_h - 1),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, _WHITE, 1, cv2.LINE_AA)


def draw_face_guide_oval(frame_bgr: np.ndarray,
                         color: tuple[int, int, int] | None = None) -> np.ndarray:
    """Return a copy of ``frame_bgr`` with a centred face-guide oval + prompt text."""
    cv2 = _cv2()
    img = frame_bgr.copy()
    h, w = img.shape[:2]
    centre = (w // 2, h // 2)
    axes = (max(30, int(w * 0.18)), max(40, int(h * 0.32)))
    oval_color = color if color is not None else STATUS_COLORS_BGR["no_face"]
    cv2.ellipse(img, centre, axes, 0, 0, 360, oval_color, 2, cv2.LINE_AA)
    prompt = "Position your face inside the oval"
    (tw, _), _ = cv2.getTextSize(prompt, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
    cv2.putText(img, prompt, (max(0, (w - tw) // 2), max(24, centre[1] - axes[1] - 14)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, oval_color, 2, cv2.LINE_AA)
    return img


def annotate_frame(frame_bgr: np.ndarray, box: Any = None, status: str | None = "detected",
                   label: str | None = None, person_id: str | None = None,
                   liveness_score: float | None = None,
                   verification_score: float | None = None,
                   show_banner: bool = True, show_scores: bool = True,
                   show_guide: bool = False) -> np.ndarray:
    """Draw box + banner + score bars for one pipeline result onto a copy of the frame.

    ``box`` may be a ``FaceBox``, a dict, or an ``(x, y, w, h)`` tuple (as
    returned in the pipeline result's ``face_box``). With ``status='no_face'``
    (or no box) only the banner — and optionally the guide oval — is drawn.
    """
    cv2 = _cv2()
    img = frame_bgr.copy()
    h, w = img.shape[:2]
    color = status_color(status)
    text = label or status_text(status, person_id)

    if show_guide and _box_xywh(box) is None:
        img = draw_face_guide_oval(img)

    xywh = _box_xywh(box)
    if xywh is not None:
        x, y, bw, bh = xywh
        _draw_corner_brackets(img, x, y, bw, bh, color)
        # Small label chip above the box (below the banner if they would collide).
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        chip_y = max(y - th - 12, 44) if show_banner else max(y - th - 12, th + 6)
        cv2.rectangle(img, (x, chip_y), (x + tw + 10, chip_y + th + 10), color, -1)
        cv2.putText(img, text, (x + 5, chip_y + th + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, _WHITE, 1, cv2.LINE_AA)

    if show_banner:
        banner_h = 40
        cv2.rectangle(img, (0, 0), (w, banner_h), color, -1)
        cv2.putText(img, text, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, _WHITE, 2, cv2.LINE_AA)

    if show_scores and (liveness_score is not None or verification_score is not None):
        bar_w = max(80, int(w * 0.35))
        y0 = h - 64
        if liveness_score is not None:
            _draw_score_bar(img, 12, y0, bar_w, "Liveness", liveness_score, color)
        if verification_score is not None:
            _draw_score_bar(img, 12, y0 + 34, bar_w, "Match", verification_score, color)
    return img
