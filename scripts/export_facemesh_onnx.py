"""Convert the Face Mesh network inside models/face_landmarker.task to ONNX."""
import argparse
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import onnxruntime as ort

# Not imported from facemeasure: the export environment does not have the package.
MODELS_DIR = Path(__file__).resolve().parents[1] / "models"
TFLITE_NAME = "face_landmarks_detector.tflite"
OPSET = 17

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", type=Path, default=MODELS_DIR / "face_landmarker.task")
    parser.add_argument("--out", type=Path, default=MODELS_DIR / "face_landmarks_detector.onnx")
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        with zipfile.ZipFile(args.task) as z:
            tflite = Path(z.extract(TFLITE_NAME, tmp))
        onnx_path = Path(tmp) / "model.onnx"
        subprocess.run(
            [sys.executable, "-m", "tf2onnx.convert", "--tflite", str(tflite),
             "--output", str(onnx_path), "--opset", str(OPSET)],
            check=True,
        )
        args.out.write_bytes(onnx_path.read_bytes())
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
