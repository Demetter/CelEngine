<p align="center">
  <img src="assets/banner.png" alt="CelEngine" width="100%">
</p>

<p align="center">
  Builds training pairs for anime upscalers from a Blu-ray and an older release of the same title
  (DVD, LaserDisc, VHS or TV capture).
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.12-1f6feb?style=flat-square" alt="Python 3.12">
  <img src="https://img.shields.io/badge/GPU-NVIDIA%20CUDA-3fb950?style=flat-square" alt="NVIDIA CUDA">
  <img src="https://img.shields.io/badge/platform-Windows-8b949e?style=flat-square" alt="Windows">
  <img src="https://img.shields.io/badge/license-Apache--2.0-8b949e?style=flat-square" alt="Apache-2.0">
</p>

<p align="center">
  <a href="#requirements">Requirements</a> ·
  <a href="#usage">Usage</a> ·
  <a href="#for-llm-agents">For LLM agents</a> ·
  <a href="#output">Output</a> ·
  <a href="#license">License</a> ·
  <a href="#credits">Credits</a>
</p>

<p align="center">
  <img src="assets/demo.png" alt="Two output pairs: older copy, aligned Blu-ray, outlines of both overlaid, and a zoom" width="100%">
  <br>
  <sub>Two output pairs. DVD tile (256 px, shown at 2×), Blu-ray tile (512 px), and the outlines of both laid over each other.</sub>
</p>

CelEngine takes the two video files as they are. It finds each shot of the older release in the Blu-ray,
picks the matching drawing, aligns the Blu-ray frame to it, and writes 512 px Blu-ray tiles with matching
256 px tiles of the older release (or 768 px / 384 px with `--tile-size 768`). When the older release's
frame is a blend of two drawings, the frame before and the frame after it are tried instead. Grain-immune
tile scoring places crops on actual ink and detail rather than grainy skies, while unilateral text,
borders, blank post-clean tiles, scroll-shifted credits and near-duplicate tiles (via hybrid DINOv2 +
DCT pHash dedup) are left out. With `--clean`, a self-contained pure-PyTorch cleaning pipeline runs inline
using bundled portable weights: **CelPurify-T V2** (up to 9-frame tile-temporal denoising and decompression),
**CelColor V2.6** (whole-frame pure-color matching with zero full-resolution pixel convolutions), and
**DeFringe V6.0** (green-locked, anti-ringing lateral chromatic aberration and red halation removal).

## Requirements

- Windows with an NVIDIA GPU (CUDA)
- Python 3.12
- `ffmpeg` and `ffprobe` on the path. The fast scan uses NVDEC and `scale_cuda`; pass `--no-nvdec` to decode on the CPU.
- Python packages, see `requirements.txt`: `torch`, `numpy`, `opencv-python`, `safetensors` (`triton-windows` is only needed if opting into `--cleaner legacy`)
- **Bundled portable cleaning weights (included in `celengine/weights/`, zero external repo required for `--clean` / `clean`):**
  - `celpurify_v2_prod.safetensors` (14.6 MB — CelPurify-T V2 tile-temporal cleaner, `T <= 9`)
  - `celpurify_v3_prod.safetensors` (14.8 MB — CelPurify-T V3, the newer cleaner: neighbouring frames are lined up per pixel before they are merged; see "CelPurify-T V3" below)
  - `celcolor_v2_prod.safetensors` (4.0 MB — CelColor V2.6 whole-frame pure-color matcher)
- **Optional (only if opting into `--cleaner legacy` or `--color-matcher bgcc`):** [VSR-Dataset-Creator](https://github.com/bendelmusic/VSR-Dataset-Creator) by Bendel
  with its model files (`1x_bndl_animedenoise_v3.safetensors`, `prism_h264_scunet.safetensors`, `2x_bndl_anicc.safetensors`).
  Install it in your environment or set `CELENGINE_VSR_DIR=/path/to/VSR-Dataset-Creator`. Default `--clean`, `clean`, `build`,
  `batch`, `collect`, `defringe`, `queue`, `status`, `match`, `qc` and `guide` all run standalone without it.

Downloaded automatically on first run (into `celengine/weights/` and `torch.hub` cache):
- SEA-RAFT-M weights (`searaft_spring_m.safetensors`)
- SparK ConvNeXt-Small weights (`convnextS_1kpretrained_official_style.pth`, SHA-256 verified)
- DINOv2-with-Registers (`dinov2_vits14_reg` via `torch.hub`)

Tested with Python 3.12.10, torch 2.11.0+cu128, numpy 2.5.4, opencv-python 5.1.0.95, safetensors 0.8.0,
triton-windows 3.7.1 and ffmpeg 8.1.1 on an RTX 5090.

Environment variables, all optional:

| Variable | Use |
| :-- | :-- |
| `CELENGINE_VSR_DIR` | Folder of VSR-Dataset-Creator, when it is not installed in the environment |
| `CELENGINE_CONVNEXT_WEIGHTS` | Path of an existing ConvNeXt weights file, used in place of the download |
| `CELENGINE_EXPORTS_DIR` | Exports folder for `qc` and `bench` when `--root` is not given (default `exports`) |
| `CELENGINE_QC_OUT` | Output folder for `qc` when `--out` is not given (default `qc_v5`) |

## Usage

Run Python with `-I`.

One film or episode:

```powershell
python -I celengine_cli.py build "bluray.mkv" "dvd.mkv" --out "exports\show_ep01" --name show_ep01 --contact-sheet --resume
```

Add `--analog` for LaserDisc or VHS, `--tile-size 768` for 768 px / 384 px pairs, and `--clean` to run the built-in cleaner (`CelPurify-T V2 -> Whole-Frame CelColor V2.6 -> DeFringe V6.0`) inline. Useful cleaning flags: `--temporal-frames {1,3,5,7,9}` (default `9`), `--color-matcher {celcolor,bgcc,none}` (default `celcolor`), `--cleaner {celpurify,legacy}` (default `celpurify`), `--defringe-strength 0.80`, `--no-defringe`.

### CelPurify-T V3

The V3 cleaner weights are bundled beside V2. `build`, `batch`, `collect` and `clean` still load V2 unless told
otherwise; pass `--celpurify-weights celengine/weights/celpurify_v3_prod.safetensors` to use V3 (the loader
detects the version from the file).

To run the cleaner on your own pictures:

```python
import torch
from celengine.celpurify import load_celpurify

model = load_celpurify()            # V3; load_celpurify_v2() loads V2
x = torch.rand(1, 3, 1080, 1920)    # RGB in 0..1: [B, 3, H, W] for one frame,
                                    # or [B, T, 3, H, W] for T = 3, 5, 7 or 9 consecutive frames (the middle one is cleaned)
x = x.to(next(model.parameters()))  # same device and precision as the model (half precision on a GPU)
with torch.inference_mode():
    y = model(x).clamp(0, 1)        # [B, 3, H, W]
```

Any height and width work: a size that is not a multiple of 16 is mirror-padded at the bottom / right inside
the model and cropped back. When saving to 8 bit, round (`(y * 255).round()`); cutting off the decimals darkens
the picture by half a level.

A whole library:

```powershell
python -I celengine_cli.py queue --out jobs.json --hr-dir "D:\BD\Show" --lr-dir "D:\DVD\Show" --show show
python -I celengine_cli.py queue --out jobs.json --append --pair film_ld "D:\BD\film.mkv" "D:\LD\film.mkv" --analog
python -I celengine_cli.py batch jobs.json --out-root "exports" --resume
python -I celengine_cli.py collect --input "exports" --out "final_train" --clean --hardlink --resume
```

`queue` pairs the files of two folders by episode number and checks them with `ffprobe`.
`batch` runs every job with the models loaded once; a job that fails does not stop the others.
`collect` removes tiles repeated across episodes (openings, endings, flashbacks) using hybrid DINOv2 +
64-bit DCT pHash dedup, optionally creates an episode/show-disjoint validation split with cross-split
leakage verification (`--val-split 0.10`), and cleans only what is left, so leave `--clean` off `batch`.

`jobs.json`:

```json
[{"name": "show_ep01", "hr_video": "D:/BD/ep01.mkv", "lr_video": "D:/DVD/ep01.mkv", "analog": false}]
```

Optional keys per job: `scale`, `tile_size`, `tiles_per_frame`, `burst_radius`, `max_shots`, `no_auto_crop`.

| Command | What it does |
| :-- | :-- |
| `build <hr> <lr> --out <dir>` | Full run for one pair of files |
| `queue --out <jobs.json>` | Make or extend a job list from folders, single pairs or existing exports |
| `batch <jobs.json> --out-root <dir>` | Run a job list |
| `collect --input <dir> --out <dir>` | Merge exports into `hr/` and `lr/` (or `train/` and `val/` with `--val-split`), drop cross-episode repeats |
| `clean <dir> --out <dir>` | Clean Blu-ray tiles of an existing export (`CelPurify-T V2 -> CelColor V2.6 -> DeFringe V6.0`) |
| `defringe <dir> --out <dir>` | Standalone GPU V6.0 green-locked optical de-fringe and red de-halation on already-cleaned tiles |
| `status <dir>` | Show progress of a running or finished build, batch or collect |
| `match <hr> <lr> --out <dir>` | Shot matching only |
| `qc <sources> --out <dir>` | Check existing tile pairs |
| `bench --root <exports>` | Print the benchmark tables; needs existing exports to compare against |
| `guide` | Print the operating notes |

`python -I celengine_cli.py <command> --help` lists every option.

## For LLM agents

The CLI is meant to be driven by an agent without supervision.

- `guide` prints the operating notes in one page: rules, the library workflow, the job schema, every command. `guide --json` gives the same as JSON.
- `--json-log` on `build`, `batch`, `collect` and `clean` turns stdout into JSON lines, one event per line.
- `status <dir> --json` returns the current state; `--tail-events N` adds the last N events.
- While a run is going, these files are rewritten about every 2.5 seconds and at each stage change:

| File | Content |
| :-- | :-- |
| `<out-root>/batch_status.json` | Every job with its state (queued, running, complete, error) and totals |
| `<out-root>/batch_events.jsonl` | Append-only batch events |
| `<out>/status.json` | Current stage, done / total, rate, time left, running measurements, reject counts |
| `<out>/pipeline.jsonl` | Append-only stage and progress events |
| `<out>/manifest.json` | Final record of every pair and tile |

After a failed job: read `status <out-root> --json`, fix the input, and run the same `batch ... --resume` again.

## Output

```text
exports/show_ep01/
  aligned_full/hr/        aligned Blu-ray frames
  aligned_full/lr/        matching frames of the older release
  tiles_cleaned/hr/       512 x 512 tiles (or 768 x 768 with --tile-size 768)
  tiles_cleaned/lr/       256 x 256 tiles (or 384 x 384), same file names
  dataset_index.jsonl     per-tile alignment, edge density, blockiness, anchor & quality metadata
  manifest.json
  status.json, pipeline.jsonl
  contact_sheet_v8.jpg    with --contact-sheet
```

The tile folder is called `tiles_cleaned` whether or not `--clean` ran; `hr_cleaned` in `manifest.json` says which.

`collect` writes `hr/` and `lr/` (or `train/{hr,lr}` and `val/{hr,lr}` when `--val-split` is set),
`dataset_manifest.json`, and a unified `dataset_index.jsonl` with capped `sample_weight` (`<= 4.0`) and
`is_clean_anchor` flags for downstream trainers.

## License

Apache-2.0, see [LICENSE](LICENSE). The SEA-RAFT code in `celengine/_searaft_core` is under BSD-3-Clause,
see [its licence file](celengine/_searaft_core/LICENSE).

## Credits

- [VSR-Dataset-Creator](https://github.com/bendelmusic/VSR-Dataset-Creator) by Bendel: optional legacy HR cleaning backend (`--cleaner legacy` / `--color-matcher bgcc`)
- [SEA-RAFT](https://github.com/princeton-vl/SEA-RAFT): optical flow. `celengine/_searaft_core` contains its code under BSD-3-Clause (see `celengine/_searaft_core/LICENSE`).
- [DINOv2](https://github.com/facebookresearch/dinov2): frame and tile descriptors
- [ConvNeXt](https://github.com/facebookresearch/ConvNeXt) & [SparK](https://github.com/keyu-tian/SparK): local agreement backbone and ImageNet-1K pretrained weights
- [FFmpeg](https://ffmpeg.org): decoding
