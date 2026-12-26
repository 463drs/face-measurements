"""What a phone does to a clean render: blur, sensor noise, white balance error, JPEG."""
import cv2
import numpy as np


def degrade(image: np.ndarray, face: dict) -> bytes:
    """BGR uint8 render -> JPEG file; the same `face` always gives the same bytes. Geometry does not change."""
    out = image.astype(np.float32)
    out *= np.array([2 - face["warmth"], 1.0, face["warmth"]], np.float32)
    if face["blur_px"] > 0.05:
        out = cv2.GaussianBlur(out, (0, 0), face["blur_px"])
    rng = np.random.default_rng([face["seed"], 2])
    # Shot noise: stronger in bright areas in absolute terms; half of it is shared by the channels.
    level = face["noise"] * np.sqrt(0.25 + 0.75 * np.clip(out, 0, 255) / 255)
    grain = rng.standard_normal((*out.shape[:2], 4), np.float32)
    out += level * (grain[..., :3] + grain[..., 3:]) / np.sqrt(2)
    quality = [cv2.IMWRITE_JPEG_QUALITY, face["jpeg_quality"]]
    return cv2.imencode(".jpg", np.clip(out, 0, 255).round().astype(np.uint8), quality)[1].tobytes()
