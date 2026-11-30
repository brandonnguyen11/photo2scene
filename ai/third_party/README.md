# Vendored third-party code

## TripoSR (`TripoSR/`)
- Source: https://github.com/VAST-AI-Research/TripoSR, commit `107cefd`. License: MIT (see `TripoSR/LICENSE`).
- Trimmed to the `tsr/` package, the license and the readme (~130 KB). Examples, figures, demo apps
  and the nested git history were removed to keep the repo small.
- Not modified. `ai/image_to_3d.py` adapts it at runtime:
  - marching cubes comes from scikit-image instead of the CUDA `torchmcubes` extension;
  - `rembg` and `imageio` are stubbed (backgrounds come from our SAM 2.1 matte);
  - the checkpoint is loaded with `weights_only=True`, and its ViT keys are renamed for transformers 5.
- Weights (`stabilityai/TripoSR`, MIT, ~1.7 GB) download to `~/.cache/huggingface` on first use.
  They are never stored in the repo.
