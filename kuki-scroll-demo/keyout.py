#!/usr/bin/env python3
"""Key out uniform cream background via edge flood-fill -> transparent PNGs, trimmed.
Then crop the chocolate slab to its front band so it reads as a thin layer."""
import sys
from collections import deque
from pathlib import Path
import numpy as np
from PIL import Image, ImageFilter

SRC = {
    "layer-cookie-bottom.png": "media-generation-kuki-layer-cookie-bottom-0-1f7d5348-5f07-42fe-ac56-af7577d00424.webp",
    "layer-chocolate.png": "media-generation-kuki-layer-chocolate-0-910d66a3-05a5-4832-800a-857f45b7a570.webp",
    "layer-marshmallow.png": "media-generation-kuki-layer-marshmallow-0-0e1582de-13fb-4c76-9e47-2762e134ddde.webp",
    "layer-cookie-top.png": "media-generation-kuki-layer-cookie-top-0-c508b633-e36c-424b-8de6-913944e06cb1.webp",
}
MEDIA = Path("/home/hatch/workspace/imagine_media")
OUT = Path("/home/hatch/workspace/goals/one-page-landing-page-service/files/web-service/kuki-scroll-demo/assets")
OUT.mkdir(parents=True, exist_ok=True)

def flood_bg_mask(dist, thresh=32, small=400):
    """Boolean mask of background: pixels connected to the image border with dist < thresh.
    Computed on a downscaled copy for speed, then upscaled."""
    h, w = dist.shape
    s = max(1, round(max(h, w) / small))
    ds = dist[::s, ::s]
    hh, ww = ds.shape
    bg = ds < thresh
    seen = np.zeros((hh, ww), dtype=bool)
    dq = deque()
    for x in range(ww):
        for y in (0, hh - 1):
            if bg[y, x] and not seen[y, x]:
                seen[y, x] = True; dq.append((y, x))
    for y in range(hh):
        for x in (0, ww - 1):
            if bg[y, x] and not seen[y, x]:
                seen[y, x] = True; dq.append((y, x))
    while dq:
        y, x = dq.popleft()
        for ny, nx in ((y-1, x), (y+1, x), (y, x-1), (y, x+1)):
            if 0 <= ny < hh and 0 <= nx < ww and bg[ny, nx] and not seen[ny, nx]:
                seen[ny, nx] = True; dq.append((ny, nx))
    mask = Image.fromarray((seen * 255).astype(np.uint8), "L").resize((w, h), Image.BICUBIC)
    return mask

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
    # alpha: 0 where background, 255 elsewhere; soften edge slightly
    alpha = Image.eval(bg_mask, lambda p: 255 - p).filter(ImageFilter.GaussianBlur(1.0))
    out = im.convert("RGBA")
    out.putalpha(alpha)
    bbox = alpha.point(lambda p: 255 if p > 12 else 0).getbbox()
    if bbox:
        pad = 8
        out = out.crop((max(0, bbox[0]-pad), max(0, bbox[1]-pad),
                        min(w, bbox[2]+pad), min(h, bbox[3]+pad)))
    if out_name == "layer-chocolate.png":
        # keep only the front band (face + drips), drop the big top surface
        cw, ch = out.size
        out = out.crop((0, int(ch * 0.42), cw, ch))
    out.save(OUT / out_name)
    print(out_name, out.size)
print("done")
