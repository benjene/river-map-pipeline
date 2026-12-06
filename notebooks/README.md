# Google Colab ML Training Notebooks

This directory holds self-contained Google Colab GPU training & evaluation notebooks for the active-learning ML flywheel described in [../docs/ML_FLYWHEEL.md](../docs/ML_FLYWHEEL.md).

## Planned Notebooks (Built as Verified Wave Data Accumulates)

1. `01_train_water_whitewater_seg.ipynb` (**Model M1** — Cycle 1, after Wave 2):
   - SegFormer-B4 / ConvNeXt-UNet on 6-channel patches (ESRI RGB + LiDAR/ArcticDEM HAND & slope + GRHQ distance) → `open_water`, `whitewater_rapid`, `sandbar_dry_rock`, `shadow_canopy`, `land`.
   - Exports FP16/INT8 ONNX for local CPU inference via `onnxruntime`.
2. `02_train_map_symbol_detector.ipynb` (**Model M2** — Cycle 1, after Wave 2):
   - RT-DETR / YOLOv11-OBB detector for burned-in paddling map icons & hatch strips (`camp_triangle`, `camp_tent`, `portage_icon`, `km_oval`, `access_icon`, `rapid_hatch_strip`, `leader_tip`, `north_arrow`).
3. `03_train_1d_rapid_drop.ipynb` (**Model M3** — Cycle 2, after Wave 3):
   - 1D Conv + Transformer rapid/ledge probability model along 5 m channel stations combining M1 whitewater + LiDAR/ArcticDEM drop + channel width constriction.

All notebooks support `STORAGE_BACKEND = "hf" | "drive" | "release"` using WebDataset `.tar` shards so datasets and checkpoints sync cleanly between local runs and Colab GPUs.
