#!/usr/bin/env python3
"""Photo2Scene depth estimation (Member 3: AI and Image Processing).

Turns one photograph into a depth map that the C++ app can read.

Usage:
    python depth_estimation.py --input photo.jpg --output-dir ../cache
    python depth_estimation.py --input photo.jpg --output-dir ../cache --dummy   # no model

Outputs (in --output-dir, <name> defaults to the input file's stem):
    <name>_rgb.png        preprocessed photo (EXIF-rotated, resized). Use as the texture.
    <name>_depth16.png    16-bit grayscale depth, 65535 = nearest, 0 = farthest.
    <name>_depth_vis.png  colorized preview for reports
    <name>_meta.json      timings, model, device, raw value range
    <name>_mask.png       8-bit subject matte (255 = subject): detector + SAM 2.1 (GrabCut fallback)
    <name>_people.png     8-bit instance labels: 0 = background, k = subject ranked k (1 = main)
    <name>_albedo.png     approximate intrinsic albedo (baked shading removed) for relighting

Exit codes: 0 ok, 2 bad input, 3 model/runtime error. On failure a line starting
with "ERROR:" is printed to stderr (the C++ app shows it to the user).
See docs/INTERFACES.md for the full contract.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

EXIT_OK = 0
EXIT_BAD_INPUT = 2
EXIT_MODEL_ERROR = 3

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png"}
MIN_SIDE = 16

MODEL_IDS = {
    "small": "depth-anything/Depth-Anything-V2-Small-hf",  # Apache-2.0
    "base": "depth-anything/Depth-Anything-V2-Base-hf",    # CC-BY-NC-4.0
    "large": "depth-anything/Depth-Anything-V2-Large-hf",  # CC-BY-NC-4.0
}


class InputError(Exception):
    """Problem with the user's file (maps to exit code 2)."""


# ---------------------------------------------------------------------------
# Image loading and preprocessing
# ---------------------------------------------------------------------------
def read_image(path: Path) -> np.ndarray:
    """Read an image as BGR uint8. Handles non-ASCII paths and EXIF rotation."""
    if not path.is_file():
        raise InputError(f"File not found: {path}")
    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise InputError(f"Unsupported format '{path.suffix}'. Use JPG, JPEG or PNG.")
    data = np.fromfile(str(path), dtype=np.uint8)
    # IMREAD_COLOR applies the EXIF orientation, so phone portraits come out upright.
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise InputError("The file could not be decoded as an image (corrupt or not an image).")
    h, w = image.shape[:2]
    if min(h, w) < MIN_SIDE:
        raise InputError(f"Image is too small ({w}x{h}). Minimum is {MIN_SIDE}x{MIN_SIDE}.")
    return image


def preprocess(image_bgr: np.ndarray, max_side: int) -> np.ndarray:
    """Downscale very large photos so texture upload and inference stay fast."""
    h, w = image_bgr.shape[:2]
    scale = max_side / max(h, w)
    if scale < 1.0:
        new_size = (max(1, round(w * scale)), max(1, round(h * scale)))
        image_bgr = cv2.resize(image_bgr, new_size, interpolation=cv2.INTER_AREA)
    return image_bgr


# ---------------------------------------------------------------------------
# Depth estimation
# ---------------------------------------------------------------------------
def pick_device(requested: str) -> str:
    import torch

    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def estimate_depth_model(image_rgb: np.ndarray, model_key: str, device: str) -> tuple[np.ndarray, dict]:
    """Run Depth Anything V2. Returns relative inverse depth (larger = closer)."""
    import torch
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation

    model_id = MODEL_IDS[model_key]
    device = pick_device(device)

    t0 = time.perf_counter()
    processor = AutoImageProcessor.from_pretrained(model_id)
    model = AutoModelForDepthEstimation.from_pretrained(model_id).to(device).eval()
    t_load = time.perf_counter() - t0

    inputs = processor(images=image_rgb, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}

    t1 = time.perf_counter()
    with torch.no_grad():
        predicted = model(**inputs).predicted_depth  # (1, H', W')
    # Resize back to the photo's resolution so pixels line up with the texture.
    # Done on the CPU: bicubic upsampling is not supported on every backend (e.g. MPS).
    h, w = image_rgb.shape[:2]
    predicted = predicted.float().cpu()
    t_infer = time.perf_counter() - t1
    depth = torch.nn.functional.interpolate(
        predicted.unsqueeze(1), size=(h, w), mode="bicubic", align_corners=False
    ).squeeze().numpy()

    info = {"model": model_id, "device": device,
            "model_load_ms": round(t_load * 1000, 1), "inference_ms": round(t_infer * 1000, 1)}
    return depth, info


def estimate_depth_dummy(image_rgb: np.ndarray) -> tuple[np.ndarray, dict]:
    """Synthetic depth for pipeline testing without PyTorch: a centered dome
    plus a floor that comes closer toward the bottom of the frame."""
    h, w = image_rgb.shape[:2]
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    nx, ny = (x / w - 0.5) * 2.0, (y / h - 0.5) * 2.0
    dome = np.clip(1.0 - (nx ** 2 + ny ** 2), 0.0, 1.0) ** 0.5
    floor = np.clip((y / h - 0.6) / 0.4, 0.0, 1.0)
    depth = 0.2 + 0.6 * dome + 0.3 * floor
    return depth, {"model": "dummy", "device": "cpu", "model_load_ms": 0.0, "inference_ms": 0.0}


def normalize(depth: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Robustly map to [0, 1] (1 = nearest). Percentile clipping ignores outliers."""
    depth = np.nan_to_num(depth.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    lo, hi = np.percentile(depth, [0.5, 99.5])
    if hi - lo < 1e-8:
        return np.zeros_like(depth), float(lo), float(hi)
    return np.clip((depth - lo) / (hi - lo), 0.0, 1.0), float(lo), float(hi)


# ---------------------------------------------------------------------------
# Subject matting and intrinsic decomposition
# ---------------------------------------------------------------------------
def subject_matte(image_bgr: np.ndarray, depth01: np.ndarray) -> np.ndarray:
    """Foreground matte: GrabCut (iterated graph cuts on color GMMs) seeded by depth.

    Depth gives the seeds: the nearest pixels are probable subject, the farthest pixels
    and the image border are background. Returns float32 alpha in [0, 1], feathered.
    """
    h, w = depth01.shape
    scale = min(1.0, 640.0 / max(h, w))
    small = cv2.resize(image_bgr, (max(1, round(w * scale)), max(1, round(h * scale))),
                       interpolation=cv2.INTER_AREA)
    d = cv2.resize(depth01, (small.shape[1], small.shape[0]), interpolation=cv2.INTER_AREA)
    # Depth saliency: subtract each row's background depth (a robust low percentile,
    # smoothed vertically). A floor or wall gets ~0 because it dominates its own rows;
    # an object standing in front of them pops out.
    row_ref = np.percentile(d, 35, axis=1).astype(np.float32)
    row_ref = cv2.GaussianBlur(row_ref.reshape(-1, 1), (0, 0), max(2.0, d.shape[0] / 40.0)).ravel()
    sal = np.clip(d - row_ref[:, None], 0.0, 1.0)
    sal = cv2.GaussianBlur(sal, (0, 0), 1.5)
    t = max(cv2.threshold((np.clip(sal / max(sal.max(), 1e-6), 0, 1) * 255).astype(np.uint8), 0, 255,
                          cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0] / 255.0 * sal.max(), 0.02)
    mask = np.full(d.shape, cv2.GC_PR_BGD, np.uint8)
    mask[sal > t] = cv2.GC_PR_FGD
    mask[sal > t + 0.5 * (sal.max() - t)] = cv2.GC_FGD
    mask[sal < t * 0.25] = cv2.GC_BGD
    b = max(2, small.shape[0] // 60)
    mask[:b, :] = cv2.GC_BGD
    mask[:, :b] = cv2.GC_BGD
    mask[:, -b:] = cv2.GC_BGD
    if not (mask == cv2.GC_FGD).any():
        mask[sal >= np.percentile(sal, 97)] = cv2.GC_FGD
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(small, mask, None, bgd, fgd, 5, cv2.GC_INIT_WITH_MASK)
        alpha = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 1.0, 0.0).astype(np.float32)
    except cv2.error:
        alpha = (sal > t).astype(np.float32)
    # union with strong depth saliency (recovers dark parts GrabCut confuses with background)
    alpha = np.maximum(alpha, (sal > t * 1.15).astype(np.float32))
    # keep the largest connected component (the subject), fill holes
    n, labels, stats, _ = cv2.connectedComponentsWithStats((alpha > 0.5).astype(np.uint8), 8)
    if n > 1:
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        alpha = (labels == largest).astype(np.float32)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    alpha = cv2.morphologyEx(alpha, cv2.MORPH_CLOSE, k, iterations=2)
    # erode slightly so rim vertices never pick up background depth (no fringe spikes)
    alpha = cv2.erode(alpha, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=2)
    alpha = cv2.resize(alpha, (w, h), interpolation=cv2.INTER_LINEAR)
    return np.clip(cv2.GaussianBlur(alpha, (0, 0), max(1.0, max(h, w) / 800.0)), 0.0, 1.0)


SEG_DETECTOR = "PekingU/rtdetr_v2_r50vd"     # Apache-2.0, COCO object detector
SEG_SAM = "facebook/sam2.1-hiera-small"       # Apache-2.0, promptable segmentation
CARRIED = {"sports ball", "frisbee", "baseball bat", "baseball glove", "tennis racket",
           "skateboard", "surfboard", "umbrella", "handbag", "backpack", "cell phone", "kite"}


def _box_iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def segment_subjects(image_rgb: np.ndarray, depth01: np.ndarray, device: str, max_subjects: int = 8):
    """Instance mattes for the people/objects in the photo, ranked so rank 1 is the main subject.

    1) RT-DETR finds object boxes. 2) SAM 2.1, prompted with each box, cuts a crisp matte
    (separate legs, fingers, hair; neighbours that touch stay separate). 3) Instances are
    ranked by confidence, size, centrality and nearness (depth). Things a person carries
    (ball, racket, bag) are merged into the person holding them, so they don't leave holes.

    Returns (subject_alpha float32 [0,1], label_map uint8 (0 = background, k = rank k), info).
    """
    import torch
    from transformers import (AutoImageProcessor, AutoModelForObjectDetection, Sam2Model,
                              Sam2Processor)

    device = pick_device(device)
    h, w = image_rgb.shape[:2]
    t0 = time.perf_counter()
    dproc = AutoImageProcessor.from_pretrained(SEG_DETECTOR)
    dmodel = AutoModelForObjectDetection.from_pretrained(SEG_DETECTOR).to(device).eval()
    inputs = dproc(images=image_rgb, return_tensors="pt").to(device)
    with torch.no_grad():
        out = dmodel(**inputs)
    det = dproc.post_process_object_detection(out, target_sizes=[(h, w)], threshold=0.35)[0]

    things, carried = [], []
    for score, label, box in zip(det["scores"].tolist(), det["labels"].tolist(), det["boxes"].tolist()):
        name = dmodel.config.id2label[int(label)]
        box = [max(0.0, box[0]), max(0.0, box[1]), min(float(w), box[2]), min(float(h), box[3])]
        area = (box[2] - box[0]) * (box[3] - box[1]) / float(w * h)
        if area < 0.004:
            continue
        item = {"label": name, "score": float(score), "box": box, "area": area}
        (carried if name in CARRIED else things).append(item)
    if not things:
        raise RuntimeError("no subject detected")

    # Prefer people when there are any; drop duplicate boxes.
    if any(t["label"] == "person" for t in things):
        things = [t for t in things if t["label"] == "person"]
    things.sort(key=lambda t: -t["score"])
    kept = []
    for t in things:
        if all(_box_iou(t["box"], k["box"]) < 0.7 for k in kept):
            kept.append(t)

    def rank_key(t, mask=None):
        x0, y0, x1, y1 = t["box"]
        cx, cy = (x0 + x1) / (2 * w) - 0.5, (y0 + y1) / (2 * h) - 0.5
        central = 1.25 - min(1.0, (cx * cx + 0.5 * cy * cy) ** 0.5 * 1.6)
        if mask is not None and mask.any():
            near, area = float(np.median(depth01[mask])), float(mask.mean())
        else:
            near = float(np.median(depth01[int(y0):int(y1) + 1, int(x0):int(x1) + 1]))
            area = t["area"]
        return t["score"] * area ** 0.5 * central * (0.5 + near)

    kept.sort(key=lambda t: -rank_key(t))
    kept = kept[:max_subjects]
    t_det = time.perf_counter() - t0

    # SAM 2.1: one batched call, every box at once.
    t1 = time.perf_counter()
    sproc = Sam2Processor.from_pretrained(SEG_SAM)
    smodel = Sam2Model.from_pretrained(SEG_SAM).to(device).eval()
    prompts = kept + carried
    sin = sproc(images=image_rgb, input_boxes=[[p["box"] for p in prompts]], return_tensors="pt").to(device)
    with torch.no_grad():
        sout = smodel(**sin, multimask_output=False)
    logits = sproc.post_process_masks(sout.pred_masks.cpu(), sin["original_sizes"].cpu(), binarize=False)[0]
    probs = torch.sigmoid(logits.float()).reshape(len(prompts), h, w).numpy()
    t_sam = time.perf_counter() - t1

    def clean(p: np.ndarray) -> np.ndarray:
        """Drop specks far from the main body, keep soft edges."""
        hard = (p > 0.5).astype(np.uint8)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(hard, 8)
        if n > 2:
            big = stats[1:, cv2.CC_STAT_AREA].max()
            keep = np.zeros(n, bool)
            keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= 0.04 * big
            near = cv2.dilate(keep[labels].astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
            p = np.where(near, p, 0.0)
        return p.astype(np.float32)

    subjects = []
    for i, t in enumerate(kept):
        p = clean(probs[i])
        if (p > 0.5).sum() < 0.002 * w * h:
            continue
        subjects.append({**t, "alpha": p})
    if not subjects:
        raise RuntimeError("segmentation produced no usable mask")
    # Merge carried objects into whoever touches them most (e.g. the ball in Wemby's hands).
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, w // 60) | 1, max(3, w // 60) | 1))
    for j, c in enumerate(carried):
        cm = clean(probs[len(kept) + j])
        cm_d = cv2.dilate((cm > 0.5).astype(np.uint8), k) > 0
        overlaps = [float(((s["alpha"] > 0.5) & cm_d).sum()) for s in subjects]
        best = int(np.argmax(overlaps))
        if overlaps[best] > 0:
            subjects[best]["alpha"] = np.maximum(subjects[best]["alpha"], cm)
            subjects[best].setdefault("carries", []).append(c["label"])
    # Final ranking with the real masks, then de-duplicate masks of the same thing.
    subjects.sort(key=lambda s: -rank_key(s, s["alpha"] > 0.5))
    unique = []
    for s in subjects:
        m = s["alpha"] > 0.5
        if all((m & (u["alpha"] > 0.5)).sum() / max(1, (m | (u["alpha"] > 0.5)).sum()) < 0.75 for u in unique):
            unique.append(s)

    labels = np.zeros((h, w), np.uint8)
    for r in range(len(unique), 0, -1):  # higher ranks painted last so they win overlaps
        labels[unique[r - 1]["alpha"] > 0.5] = r
    # Solid interior, soft only at the silhouette: SAM's probabilities sag inside large
    # uniform regions (white jersey), which would punch holes at the 0.5 threshold.
    hard = (unique[0]["alpha"] > 0.5).astype(np.uint8)
    ff = np.pad(hard, 1)
    cv2.floodFill(ff, None, (0, 0), 2)
    hard = ((ff[1:-1, 1:-1] != 2)).astype(np.uint8)  # holes filled
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    inner = cv2.erode(hard, disk, iterations=2).astype(np.float32)
    alpha = np.maximum(inner, unique[0]["alpha"] * hard)
    # pull the soft edge in by ~1 px so rim vertices never sample background depth
    alpha = cv2.erode(alpha, disk, iterations=1)
    alpha = cv2.GaussianBlur(alpha, (0, 0), 0.7)
    info = {
        "segmenter": f"{SEG_DETECTOR} + {SEG_SAM}",
        "detect_ms": round(t_det * 1000, 1), "sam_ms": round(t_sam * 1000, 1),
        "subjects": [{"rank": i + 1, "label": s["label"], "score": round(s["score"], 3),
                      "box": [round(v) for v in s["box"]], "carries": s.get("carries", [])}
                     for i, s in enumerate(unique)],
    }
    return np.clip(alpha, 0.0, 1.0), labels, info


def intrinsic_albedo(image_bgr: np.ndarray, strength: float = 0.75) -> np.ndarray:
    """Approximate intrinsic decomposition I = A * S (Retinex assumption).

    Shading varies smoothly while reflectance changes at edges, so the shading layer is
    estimated as an edge-preserving (bilateral) low-pass of log-luminance at several
    scales. Dividing it out flattens baked-in light so the renderer's lights dominate.
    """
    img = image_bgr.astype(np.float32) / 255.0
    lin = np.where(img <= 0.04045, img / 12.92, ((img + 0.055) / 1.055) ** 2.4)
    lum = 0.0722 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.2126 * lin[..., 2]
    loglum = np.log(np.maximum(lum, 1e-4))
    h, w = lum.shape
    shading = np.zeros_like(loglum)
    for div, sigma_space in ((8, 12.0), (4, 9.0), (2, 6.0)):
        sm = cv2.resize(loglum, (max(1, w // div), max(1, h // div)), interpolation=cv2.INTER_AREA)
        sm = cv2.bilateralFilter(sm.astype(np.float32), d=0, sigmaColor=0.35, sigmaSpace=sigma_space)
        shading += cv2.resize(sm, (w, h), interpolation=cv2.INTER_LINEAR) / 3.0
    s = np.exp(shading)
    s_ref = np.exp(np.median(shading))
    ratio = np.clip(s_ref / np.maximum(s, 1e-4), 0.25, 4.0) ** strength
    albedo = np.clip(lin * ratio[..., None], 0.0, 1.0)
    srgb = np.where(albedo <= 0.0031308, albedo * 12.92, 1.055 * albedo ** (1 / 2.4) - 0.055)
    return np.round(srgb * 255.0).astype(np.uint8)


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------
def write_png(path: Path, image: np.ndarray) -> None:
    ok, buf = cv2.imencode(".png", image)
    if not ok:
        raise RuntimeError(f"Could not encode {path.name}")
    buf.tofile(str(path))  # tofile handles non-ASCII paths on Windows


def main() -> int:
    parser = argparse.ArgumentParser(description="Photo2Scene depth estimation")
    parser.add_argument("--input", required=True, help="JPG/PNG photo")
    parser.add_argument("--output-dir", required=True, help="Folder for results")
    parser.add_argument("--name", help="Output file prefix (default: input stem)")
    parser.add_argument("--model", choices=sorted(MODEL_IDS), default="small")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    parser.add_argument("--max-side", type=int, default=2048, help="Downscale larger photos")
    parser.add_argument("--dummy", action="store_true", help="Synthetic depth, no model")
    parser.add_argument("--segmenter", choices=["auto", "sam", "grabcut"], default="auto",
                        help="auto: detector + SAM 2.1, falling back to GrabCut if unavailable")
    args = parser.parse_args()

    t_start = time.perf_counter()
    try:
        image_bgr = preprocess(read_image(Path(args.input)), args.max_side)
    except InputError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return EXIT_BAD_INPUT

    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    try:
        if args.dummy:
            raw, info = estimate_depth_dummy(image_rgb)
        else:
            raw, info = estimate_depth_model(image_rgb, args.model, args.device)
    except ImportError as e:
        print(f"ERROR: Missing Python package ({e.name}). Run: pip install -r ai/requirements.txt",
              file=sys.stderr)
        return EXIT_MODEL_ERROR
    except Exception as e:  # noqa: BLE001 - report anything the model throws
        print(f"ERROR: Depth model failed: {type(e).__name__}: {e}", file=sys.stderr)
        return EXIT_MODEL_ERROR

    depth01, raw_min, raw_max = normalize(raw)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = args.name or Path(args.input).stem
    paths = {
        "rgb": out_dir / f"{name}_rgb.png",
        "depth16": out_dir / f"{name}_depth16.png",
        "depth_vis": out_dir / f"{name}_depth_vis.png",
        "meta": out_dir / f"{name}_meta.json",
        "mask": out_dir / f"{name}_mask.png",
        "albedo": out_dir / f"{name}_albedo.png",
        "people": out_dir / f"{name}_people.png",
    }
    try:
        write_png(paths["rgb"], image_bgr)
        write_png(paths["depth16"], np.round(depth01 * 65535.0).astype(np.uint16))
        vis = cv2.applyColorMap(np.round(depth01 * 255.0).astype(np.uint8), cv2.COLORMAP_INFERNO)
        write_png(paths["depth_vis"], vis)
        t_post = time.perf_counter()
        alpha, labels = None, None
        if args.segmenter != "grabcut" and not args.dummy:
            try:
                alpha, labels, seg_info = segment_subjects(image_rgb, depth01, args.device)
                info.update(seg_info)
            except Exception as e:  # noqa: BLE001 - fall back to the classic matte
                if args.segmenter == "sam":
                    raise
                print(f"warning: SAM segmentation unavailable ({type(e).__name__}: {e}); using GrabCut",
                      file=sys.stderr)
        if alpha is None:
            alpha = subject_matte(image_bgr, depth01)
            labels = (alpha > 0.5).astype(np.uint8)
            info["segmenter"] = "grabcut"
        write_png(paths["mask"], np.round(alpha * 255).astype(np.uint8))
        write_png(paths["people"], labels)
        write_png(paths["albedo"], intrinsic_albedo(image_bgr))
        info["postprocess_ms"] = round((time.perf_counter() - t_post) * 1000, 1)
    except Exception as e:  # noqa: BLE001
        print(f"ERROR: Could not write results: {e}", file=sys.stderr)
        return EXIT_MODEL_ERROR

    h, w = image_bgr.shape[:2]
    meta = {
        **info,
        "input": str(Path(args.input).resolve()),
        "width": w,
        "height": h,
        "convention": "depth16: 65535 = nearest, 0 = farthest (relative inverse depth)",
        "raw_min": raw_min,
        "raw_max": raw_max,
        "total_ms": round((time.perf_counter() - t_start) * 1000, 1),
        "outputs": {k: str(v) for k, v in paths.items()},
    }
    paths["meta"].write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps({"ok": True, **{k: meta[k] for k in ("model", "device", "width", "height", "total_ms")}}))
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
