"""Select likely interior photographs with a local CLIP image encoder."""
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps


def classify_files(folder, names):
    here = Path(__file__).resolve().parent
    prompts = np.load(here / "scene-prompts.npz")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    network = ort.InferenceSession(str(here / "room-clip.onnx"), options,
                                   providers=["CPUExecutionProvider"])
    mean = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
    std = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)
    result = {}
    split = int(prompts["positives"])
    for name in names:
        try:
            with Image.open(folder / name) as source:
                img = ImageOps.exif_transpose(source).convert("RGB")
                if min(img.size) < 120:
                    result[name] = False
                    continue
                crop = ImageOps.fit(img, (224, 224), method=Image.Resampling.BICUBIC)
                pixels = (np.asarray(crop, dtype=np.float32) / 255 - mean) / std
            vector = network.run(["image_embeds"], {"pixel_values": pixels.transpose(2, 0, 1)[None]})[0][0]
            scores = prompts["embeddings"] @ (vector / np.linalg.norm(vector))
            indoor = float(scores[:split].max())
            result[name] = indoor >= 0.20 and indoor - float(scores[split:].max()) >= 0.017
        except (OSError, ValueError):
            continue
    return result


if __name__ == "__main__":
    print(json.dumps(classify_files(Path(sys.argv[1]), sys.argv[2:])))
