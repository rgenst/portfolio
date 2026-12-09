#!/usr/bin/env python3
"""Key out cream background via edge flood-fill -> transparent PNGs, trimmed.
Adapted from kuki-scroll-demo/keyout.py; cake layers keep their full disc."""
import sys
sys.path.insert(0, "/home/hatch/workspace/goals/one-page-landing-page-service/files/web-service/kuki-scroll-demo")
from pathlib import Path
from keyout import flood_bg_mask
import numpy as np
from PIL import Image, ImageFilter

SRC = {
    "layer-sponge-bottom.png": "media-generation-kuki-cake-layer-sponge-bottom-0-1657d9c5-2534-4f8c-b00d-25946be93f86.webp",
    "layer-cream.png": "media-generation-kuki-cake-layer-cream-0-44985b1c-2b56-4bc6-bcdc-94964cb5fefe.webp",
    "layer-strawberry.png": "media-generation-kuki-cake-layer-strawberry-0-a3fe3921-a64f-4f5f-aedc-34b82cd61207.webp",
    "layer-ganache-top.png": "media-generation-kuki-cake-layer-top-cherry-0-94dff210-c16c-46fe-842b-b59389880660.webp",
}
MEDIA = Path("/home/hatch/workspace/imagine_media")
OUT = Path("/home/hatch/workspace/goals/one-page-landing-page-service/files/web-service/kuki-cake-demo/assets")
OUT.mkdir(parents=True, exist_ok=True)

for out_name, src_name in SRC.items():
    im = Image.open(MEDIA / src_name).convert("RGB")
    a = np.asarray(im).astype(np.float32)
    h, w, _ = a.shape
    patches = np.concatenate([
        a[:24, :24].reshape(-1, 3), a[:24, -24:].reshape(-1, 3),
        a[-24:, :24].reshape(-1, 3), a[-24:, -24:].reshape(-1, 3),
    ])
    bg = np.median(patches, axis=0)
    dist = np.sqrt(((a - bg) ** 2).sum(axis=2))
    bg_mask = flood_bg_mask(dist)
    alpha = Image.eval(bg_mask, lambda p: 255 - p).filter(ImageFilter.GaussianBlur(1.0))
    out = im.convert("RGBA")
    out.putalpha(alpha)
    bbox = alpha.point(lambda p: 255 if p > 12 else 0).getbbox()
    if bbox:
        pad = 8
        out = out.crop((max(0, bbox[0]-pad), max(0, bbox[1]-pad),
                        min(w, bbox[2]+pad), min(h, bbox[3]+pad)))
    out.save(OUT / out_name)
    print(out_name, out.size)
print("done")
