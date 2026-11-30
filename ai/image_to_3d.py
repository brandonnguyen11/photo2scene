#!/usr/bin/env python3
"""Photo2Scene full-3D completion: one photo + subject matte -> a closed, textured 360° mesh.

The depth pipeline (depth_estimation.py) only sees the visible side of the subject. This
script asks a learned image-to-3D model, TripoSR (Tochilkin et al. 2024, MIT license:
a ViT image encoder -> triplane transformer -> NeRF-style density/colour decoder trained on
Objaverse), to predict the hidden back and sides. The surface is extracted with marching
cubes from the density field, and colour comes from the predicted colour field. The front
of the object is then re-textured from the photo itself where the photo actually sees it.

Usage:
    python image_to_3d.py --rgb cache/x_rgb.png --mask cache/x_mask.png --output-dir cache --name x

Outputs (in --output-dir):
    <name>_full3d.obj    mesh: positions, UVs, faces. Frame: +Y up, the photo's camera looks
                         down -Z (the visible side faces +Z), same as the depth reconstruction.
    <name>_full3d.png    texture atlas
    <name>_full3d.json   timings, model, vertex/triangle counts

Exit codes: 0 ok, 2 bad input, 3 model/runtime error ("ERROR:" line on stderr).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import types
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
TRIPOSR_DIR = HERE / "third_party" / "TripoSR"
MODEL_ID = "stabilityai/TripoSR"


def install_shims() -> None:
    """TripoSR imports a CUDA marching-cubes extension, rembg and imageio; we need none of them.
    Provide marching cubes through scikit-image and stub the rest (backgrounds come from our matte)."""
    import torch
    from skimage.measure import marching_cubes as sk_mc

    def marching_cubes(vol, thresh):
        v, f, _, _ = sk_mc(vol.detach().cpu().numpy().astype(np.float32), float(thresh))
        # torchmcubes returns (x, y, z) = (dim2, dim1, dim0); TripoSR swaps back afterwards.
        v = np.ascontiguousarray(v[:, ::-1])
        return torch.from_numpy(v.copy()).float(), torch.from_numpy(f.astype(np.int64))

    sys.modules.setdefault("torchmcubes", types.SimpleNamespace(marching_cubes=marching_cubes))
    sys.modules.setdefault("rembg", types.ModuleType("rembg"))
    sys.modules.setdefault("imageio", types.ModuleType("imageio"))
    if str(TRIPOSR_DIR) not in sys.path:
        sys.path.insert(0, str(TRIPOSR_DIR))


def load_triposr(device: str):
    """TSR.from_pretrained, but (a) loads the checkpoint with weights_only=True (plain tensors,
    no pickled code) and (b) renames the ViT encoder keys: the checkpoint was saved with
    transformers 4.x names (encoder.layer.N.attention.attention.query ...), transformers 5
    calls the same tensors layers.N.attention.q_proj ...)."""
    import re

    import torch
    from huggingface_hub import hf_hub_download
    from omegaconf import OmegaConf
    from tsr.system import TSR

    cfg = OmegaConf.load(hf_hub_download(MODEL_ID, "config.yaml"))
    OmegaConf.resolve(cfg)
    model = TSR(cfg)
    ckpt = torch.load(hf_hub_download(MODEL_ID, "model.ckpt"), map_location="cpu", weights_only=True)
    expected = set(model.state_dict().keys())
    if not set(ckpt.keys()) <= expected:
        renames = [
            (r"\.encoder\.layer\.(\d+)\.attention\.attention\.query\.", r".layers.\1.attention.q_proj."),
            (r"\.encoder\.layer\.(\d+)\.attention\.attention\.key\.", r".layers.\1.attention.k_proj."),
            (r"\.encoder\.layer\.(\d+)\.attention\.attention\.value\.", r".layers.\1.attention.v_proj."),
            (r"\.encoder\.layer\.(\d+)\.attention\.output\.dense\.", r".layers.\1.attention.o_proj."),
            (r"\.encoder\.layer\.(\d+)\.intermediate\.dense\.", r".layers.\1.mlp.fc1."),
            (r"\.encoder\.layer\.(\d+)\.output\.dense\.", r".layers.\1.mlp.fc2."),
            (r"\.encoder\.layer\.(\d+)\.", r".layers.\1."),
        ]
        fixed = {}
        for k, v in ckpt.items():
            if k not in expected:
                for pat, rep in renames:
                    k2 = re.sub(pat, rep, k)
                    if k2 != k:
                        k = k2
                        break
            fixed[k] = v
        ckpt = fixed
    missing, unexpected = model.load_state_dict(ckpt, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"checkpoint mismatch: missing {missing[:4]}... unexpected {unexpected[:4]}...")
    model.renderer.set_chunk_size(8192)
    return model.to(device).eval()


COND_DISTANCE, COND_FOVY_DEG = 1.9, 40.0  # TripoSR's conditioning camera (on +X, looking at the origin)


def project_cond(v: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray]:
    """TripoSR frame (+X toward the camera, +Z up, +Y right) -> conditioning-image pixels + depth."""
    t = np.tan(np.radians(COND_FOVY_DEG) * 0.5)
    d = COND_DISTANCE - v[:, 0]
    u = (v[:, 1] / (d * t) * 0.5 + 0.5) * size
    r = (0.5 - v[:, 2] / (d * t) * 0.5) * size
    return np.stack([u, r], 1), d


def bake_atlas(v, f, n, vcol, rgb, alpha, crop, cell: int = 5):
    """Texture atlas with one small cell per triangle (no unwrapping needed). Each texel takes
    the photo's colour where the photo sees that surface point (re-projected through the
    conditioning camera, occlusion-tested) and TripoSR's predicted colour elsewhere."""
    size = 512
    bx0, by0, side = crop
    uv, depth = project_cond(v, size)
    # Fit the projection to the actual matte silhouette (absorbs small camera mismatches).
    ys, xs = np.where(alpha > 0.5)
    mx0, mx1 = (xs.min() - bx0) / side * size, (xs.max() + 1 - bx0) / side * size
    my0, my1 = (ys.min() - by0) / side * size, (ys.max() + 1 - by0) / side * size
    px0, py0 = uv.min(0)
    px1, py1 = uv.max(0)
    sc = 0.5 * ((mx1 - mx0) / max(px1 - px0, 1e-6) + (my1 - my0) / max(py1 - py0, 1e-6))
    uv = (uv - [(px0 + px1) / 2, (py0 + py1) / 2]) * sc + [(mx0 + mx1) / 2, (my0 + my1) / 2]
    # Visibility from the photo camera: facing it and not hidden (vertex z-buffer).
    to_cam = np.array([COND_DISTANCE, 0, 0])[None] - v
    to_cam /= np.linalg.norm(to_cam, axis=1, keepdims=True)
    facing = (n * to_cam).sum(1)
    zr = 192
    zi = np.clip((uv / size * zr).astype(int), 0, zr - 1)
    zbuf = np.full((zr, zr), np.inf)
    np.minimum.at(zbuf, (zi[:, 1], zi[:, 0]), depth)
    zbuf = cv2.erode(zbuf.astype(np.float32), np.ones((3, 3), np.uint8))  # fill pinholes (min filter)
    visible = depth <= zbuf[zi[:, 1], zi[:, 0]] + 0.03
    in_matte = alpha[np.clip((by0 + uv[:, 1] / size * side).astype(int), 0, alpha.shape[0] - 1),
                     np.clip((bx0 + uv[:, 0] / size * side).astype(int), 0, alpha.shape[1] - 1)] > 0.5
    wv = np.clip((facing - 0.05) / 0.55, 0.0, 1.0) * visible * in_matte
    # Colour-match the predicted colour field to the photo where both see the surface (per-channel
    # gain in linear light), so the hidden side continues the photo instead of meeting it at a seam.
    sel = wv > 0.6
    if sel.sum() > 50:
        pu = np.clip((bx0 + uv[sel, 0] / size * side).astype(int), 0, rgb.shape[1] - 1)
        pv = np.clip((by0 + uv[sel, 1] / size * side).astype(int), 0, rgb.shape[0] - 1)
        lin = lambda c: np.power(np.clip(c, 0, 1), 2.2)
        gain = np.clip(np.median(lin(rgb[pv, pu]), 0) / np.maximum(np.median(lin(vcol[sel]), 0), 1e-4), 0.5, 2.5)
        vcol = np.power(np.clip(lin(vcol) * gain, 0, 1), 1 / 2.2)

    T = len(f)
    grid = int(np.ceil(np.sqrt(T)))
    W = grid * cell
    tid = np.arange(T)
    ox, oy = (tid % grid) * cell, (tid // grid) * cell
    # texel offsets inside a cell; the triangle's corners sit at (1,1), (cell-1,1), (1,cell-1)
    gy, gx = np.mgrid[0:cell, 0:cell]
    gx, gy = gx.ravel() + 0.5, gy.ravel() + 0.5
    leg = cell - 2.0
    b1 = np.clip((gx - 1.0) / leg, 0, 1)[None].repeat(T, 0)
    b2 = np.clip((gy - 1.0) / leg, 0, 1)[None].repeat(T, 0)
    over = np.maximum(b1 + b2 - 1.0, 0.0)
    b1 -= over * 0.5
    b2 -= over * 0.5
    b0 = 1.0 - b1 - b2
    i0, i1, i2 = f[:, 0], f[:, 1], f[:, 2]

    def lerp(a):  # per-vertex attribute -> per-texel
        return (b0[..., None] * a[i0][:, None] + b1[..., None] * a[i1][:, None] + b2[..., None] * a[i2][:, None])

    col = lerp(vcol.astype(np.float32))
    w = lerp(wv[:, None].astype(np.float32))[..., 0]
    puv = lerp(uv.astype(np.float32))
    sx = (bx0 + puv[..., 0] / size * side).astype(np.float32)
    sy = (by0 + puv[..., 1] / size * side).astype(np.float32)
    # remap limits map dimensions to < 32767: lay the samples out 4096 wide
    N = sx.size
    rows = -(-N // 4096)
    mx = np.zeros(rows * 4096, np.float32)
    my = np.zeros(rows * 4096, np.float32)
    mx[:N], my[:N] = sx.ravel(), sy.ravel()
    photo = cv2.remap(rgb, mx.reshape(rows, 4096), my.reshape(rows, 4096), cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_REPLICATE).reshape(-1, 3)[:N].reshape(T, cell * cell, 3)
    texel = col * (1 - w[..., None]) + photo * w[..., None]
    tex = np.zeros((W, W, 3), np.float32)
    ty = (oy[:, None] + gy[None].astype(int)).ravel()
    tx = (ox[:, None] + gx[None].astype(int)).ravel()
    tex[ty, tx] = texel.reshape(-1, 3)
    corner = np.array([[1.0, 1.0], [cell - 1.0, 1.0], [1.0, cell - 1.0]])
    tuv = (np.stack([ox, oy], 1)[:, None, :] + corner[None]) / W  # (T, 3, 2), v measured from the top
    return tex, tuv, float(wv.mean())


def write_obj(path: Path, v, n, f, tuv, tex_name: str) -> None:
    """OBJ with per-corner UVs (standard: v from the bottom) and smooth per-vertex normals."""
    T = len(f)
    lines = [f"# Photo2Scene full-3D (TripoSR) - {len(v)} vertices, {T} triangles\n", f"mtllib {tex_name}.mtl\n"]
    lines += [f"v {a:.5f} {b:.5f} {c:.5f}\n" for a, b, c in v]
    lines += [f"vn {a:.4f} {b:.4f} {c:.4f}\n" for a, b, c in n]
    flat = tuv.reshape(-1, 2)
    lines += [f"vt {a:.6f} {1.0 - b:.6f}\n" for a, b in flat]
    lines.append("usemtl full3d\n")
    for t in range(T):
        a, b, c = f[t] + 1
        k = 3 * t + 1
        lines.append(f"f {a}/{k}/{a} {b}/{k + 1}/{b} {c}/{k + 2}/{c}\n")
    path.write_text("".join(lines))
    (path.parent / f"{tex_name}.mtl").write_text(f"newmtl full3d\nKd 1 1 1\nmap_Kd {tex_name}.png\n")


def prepare_input(rgb: np.ndarray, alpha: np.ndarray, ratio: float = 0.85, size: int = 512):
    """Crop the subject, pad to a square with the subject filling `ratio`, grey background
    (what TripoSR was trained on). Returns the image and the crop box for re-projection."""
    ys, xs = np.where(alpha > 0.5)
    if len(xs) < 16:
        raise ValueError("the subject matte is empty")
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    side = int(max(x1 - x0, y1 - y0) / ratio)
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    bx0, by0 = int(round(cx - side / 2)), int(round(cy - side / 2))
    h, w = alpha.shape
    canvas = np.full((side, side, 3), 0.5, np.float32)
    a_can = np.zeros((side, side), np.float32)
    sx0, sy0 = max(bx0, 0), max(by0, 0)
    sx1, sy1 = min(bx0 + side, w), min(by0 + side, h)
    canvas[sy0 - by0:sy1 - by0, sx0 - bx0:sx1 - bx0] = rgb[sy0:sy1, sx0:sx1]
    a_can[sy0 - by0:sy1 - by0, sx0 - bx0:sx1 - bx0] = alpha[sy0:sy1, sx0:sx1]
    img = canvas * a_can[..., None] + 0.5 * (1.0 - a_can[..., None])
    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    return img, (bx0, by0, side)


def main() -> int:
    ap = argparse.ArgumentParser(description="Photo2Scene full-3D completion (TripoSR)")
    ap.add_argument("--rgb", required=True)
    ap.add_argument("--mask", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    ap.add_argument("--resolution", type=int, default=256, help="marching-cubes grid")
    ap.add_argument("--smooth", type=int, default=30, help="Taubin smoothing iterations (0 = off)")
    ap.add_argument("--raw", action="store_true", help="debug: dump the raw TripoSR mesh as PLY")
    args = ap.parse_args()

    t0 = time.perf_counter()
    rgb_bgr = cv2.imread(args.rgb, cv2.IMREAD_COLOR)
    mask = cv2.imread(args.mask, cv2.IMREAD_GRAYSCALE)
    if rgb_bgr is None or mask is None:
        print("ERROR: could not read the photo or its subject matte (run depth estimation first)", file=sys.stderr)
        return 2
    if mask.shape != rgb_bgr.shape[:2]:
        mask = cv2.resize(mask, (rgb_bgr.shape[1], rgb_bgr.shape[0]), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    alpha = mask.astype(np.float32) / 255.0
    try:
        img, crop = prepare_input(rgb, alpha)
    except ValueError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2

    try:
        import torch
        install_shims()
        from PIL import Image

        if args.device == "auto":
            device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
        else:
            device = args.device
        t1 = time.perf_counter()
        model = load_triposr(device)
        t_load = time.perf_counter() - t1
        t2 = time.perf_counter()
        with torch.no_grad():
            codes = model([Image.fromarray((img * 255).astype(np.uint8))], device=device)
        mesh = model.extract_mesh(codes, True, resolution=args.resolution)[0]
        t_infer = time.perf_counter() - t2
    except ImportError as e:
        print(f"ERROR: Missing Python package ({e.name}). Run: pip install -r ai/requirements.txt", file=sys.stderr)
        return 3
    except Exception as e:  # noqa: BLE001
        print(f"ERROR: TripoSR failed: {type(e).__name__}: {e}", file=sys.stderr)
        return 3

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if args.raw:
        mesh.export(out / f"{args.name}_raw.ply")

    t3 = time.perf_counter()
    # Keep the main body (TripoSR occasionally adds small floaters), make faces point outward
    # (scikit-image winds marching-cubes triangles the other way round from torchmcubes).
    parts = mesh.split(only_watertight=False)
    if len(parts) > 1:
        mesh = max(parts, key=lambda m: len(m.faces))
    v = np.asarray(mesh.vertices, np.float64)
    f = np.asarray(mesh.faces, np.int64)
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    if (fn * (v[f].mean(1) - v.mean(0))).sum() < 0:
        f = f[:, [0, 2, 1]]
        mesh = type(mesh)(vertices=v, faces=f, vertex_colors=mesh.visual.vertex_colors, process=False)
    # Marching cubes on a 256^3 density grid leaves voxel-scale ripples ("hammered" look under
    # a low sun). Taubin lambda|mu smoothing removes them without shrinking the shape.
    import trimesh.smoothing
    trimesh.smoothing.filter_taubin(mesh, lamb=0.5, nu=-0.53, iterations=args.smooth)
    v = np.asarray(mesh.vertices, np.float64)
    n = np.asarray(mesh.vertex_normals, np.float64)
    vcol = np.asarray(mesh.visual.vertex_colors, np.float32)[:, :3] / 255.0
    tex, tuv, front = bake_atlas(v, f, n, vcol, rgb, alpha, crop)
    # TripoSR frame (camera on +X, +Z up, +Y right) -> ours (camera on +Z, +Y up, +X right)
    perm = [1, 2, 0]
    write_obj(out / f"{args.name}_full3d.obj", v[:, perm], n[:, perm], f, tuv, f"{args.name}_full3d")
    srgb = np.clip(tex, 0, 1)
    cv2.imwrite(str(out / f"{args.name}_full3d.png"), cv2.cvtColor((srgb * 255 + 0.5).astype(np.uint8), cv2.COLOR_RGB2BGR))
    t_bake = time.perf_counter() - t3
    info = {"model": MODEL_ID, "device": device, "load_ms": round(t_load * 1000), "infer_ms": round(t_infer * 1000),
            "bake_ms": round(t_bake * 1000), "photo_textured_fraction": round(front, 3),
            "vertices": int(len(v)), "triangles": int(len(f)), "texture": int(tex.shape[0]),
            "total_ms": round((time.perf_counter() - t0) * 1000)}
    (out / f"{args.name}_full3d.json").write_text(json.dumps(info, indent=2))
    print(json.dumps({"ok": True, **info}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
