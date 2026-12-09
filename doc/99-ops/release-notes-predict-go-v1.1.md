# Release Notes — predict-go program v1.1

English GitHub Release body mirrors this document. Packaging layout: `defects/predict_go/dist/README.md`.

## Scope

Windows / Linux edge inference binary for encrypted ONNX (RT-DETR / YOLO), GPU License, HTTP path API. **Program package** `dist/program-v1.1/` is separate from **model packages** `dist/models/v3.3.xx/` (license travels with the model version).

## Highlights

- **`version=v1.1`** startup log (`-ldflags -X main.appVersion=v1.1`); `flavor=ort-new` pairs with ORT ≥1.24 (field Win10 / 2080 Ti: ORT **1.24.4** GPU + CUDA 12 / cuDNN 9).
- **Python-aligned `post_process`**: same-class NMS (`ior_same`), `suppress_by_class`, `cross_class_suppress` after full-image merge.
- **HTTP concurrency**: only GPU/engine critical section is locked; request handlers stay concurrent.
- **Logging**: drop per-request `predict cameras=…`; emit **one stats line per minute** (`reqs` / `images` / `errs` / `mean_elapsed_ms` / `whole_fps`).
- **Packaging**: program vs model split; Zig (or MinGW) cross-compile notes in `doc/99-ops/run_go.md`.

## Field install (Windows)

1. Unpack program `program-v1.1` (exe + `third_party_win` ORT + base `config/predict.json`).
2. Overlay one model pack `models/v3.3.xx` (`license.json` + enc/meta + scheme / algorithm `predict.json`). Do not reuse an old license with a new enc.
3. Run `scanly-defects-go.exe`; expect `version=v1.1` and matching `model_id`.

## Artifacts (this release)

| Artifact | Notes |
|:---|:---|
| `scanly-defects-go.exe` | Win x86-64, `ort-new`, `v1.1` |
| ORT win-x64-gpu **1.24.4** DLLs | Under `third_party_win/onnxruntime/` in the program zip |
| Source tag | `predict-go-v1.1` |

Model packs (3.3.24 / 3.3.25, …) are delivered separately; not attached to the GitHub source tag by default.

## Docs

- Ops: `doc/99-ops/run_go.md`
- README: `defects/predict_go/README.md`
- Dist layout: `defects/predict_go/dist/README.md` (local packaging; `dist/` is gitignored)
