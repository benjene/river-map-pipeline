# Evidence-Gated ML Flywheel (Optional Google Colab GPU Plan)

**Core rule: `agy` subagent sessions + deterministic GIS/LiDAR do ~95% of the work.** We do **not** train ML models speculatively—Colab GPUs stay strictly optional and **evidence-gated**, triggered only if Waves 1–2 empirical scorecards reveal a genuine pixel-level bottleneck that deterministic Python + 1 m LiDAR + `agy` vision subagents cannot cleanly solve.

| Candidate Model | Trigger Threshold (From Wave 1–2 Scorecards) | Default Status |
|---|---|---|
| **M1. Multimodal Water / Whitewater / Sandbar / Canopy Segmenter** | Trigger ONLY if `channel_via` overrides remain **> 10 / 100 km** after adding 1 m HRDEM LiDAR + Toporama hydrography | Stand-by (highest-ROI candidate if dark-green/silty rivers stay noisy) |
| **M2. Burned-In Map Symbol Detector** | Trigger ONLY if pure `agy` vision subagents miss **> 5%** of small icons or show **> 40 m** anchor drift on dense Leduc/Faubert tiles | Stand-by |
| **M3. 1D Along-Channel Rapid & Drop Detector** | Trigger ONLY if heuristic `(whitewater + 1 m LiDAR slope)` snapping still requires **> 35%** hand `from`/`to` moves | Stand-by |
| **M4. Degraded Topo Grid Segmenter** | Trigger ONLY if classical `grid_detector.py` drops **< 95%** auto-success on B&W photocopies | **Retired unless needed** (classical detector scored 10/10 across all 5 grid styles in Wave 0) |

When a trigger fires, verified early waves export pixel-exact WebDataset `.tar` shards for Colab GPU training, export quantized ONNX weights for fast local CPU `onnxruntime` inference, and promote only if beating the prior baseline on a frozen 10-river held-out test set.

---

## 1. The Four Models (Ordered by ROI)

### Model M1 (Highest ROI): Multimodal Water / Whitewater / Sandbar / Canopy Segmenter
- **Problem solved:** Replaces fragile hand-tuned RGB heuristics (`B - R > 12`, black-water seeding) that struggled on Moisie's dark green ruffled water, pale sandbars vs. foam, bedrock shelves beside falls, canyon shade, and narrow tree-canopied creeks.
- **Architecture:** `SegFormer-B4` or `ConvNeXt-Small + UPerNet/UNet` (`timm` + PyTorch), trained on 512×512 chips at 1.5 m/px (~768 m per chip).
- **Inputs (6 channels):**
  1–3. ESRI World Imagery RGB (normalized)
  4. LiDAR / ArcticDEM Height Above Nearest Drainage (HAND / relative height above river water surface; 0-mask channel if unavailable)
  5. LiDAR / ArcticDEM local terrain slope
  6. Signed distance to GRHQ/NHN vector water polygon
- **Outputs (5 semantic classes):** `0: land`, `1: open_water`, `2: whitewater_rapid`, `3: sandbar_or_dry_rock`, `4: shadow_or_overhanging_canopy`
- **Training Labels (Auto-Generated from Verified Waves!):**
  - Positive `open_water` / `whitewater_rapid` strips derived from QA-verified `channel` & `rapids` (buffered adaptively by local water width) + verified `SatWater` consensus pixels.
  - **Hard Negative Mining:** Every `channel_via.csv` override from blind QA reviewers explicitly marks a place where the previous pipeline stepped onto a dry sandbar, rock shelf, forest strip, or wrong arm—we weight patches around every override 5× during training!
- **Deployment:** Exported to quantized FP16/INT8 **ONNX** (`m1_water_seg_vN.onnx`) for fast CPU tile inference via `onnxruntime`.

### Model M2 (High ROI for Burned-In Maps): Map Symbol & Anchor Detector
- **Problem solved:** ~85%+ of guides (Leduc, Faubert, Gagnon, Kovac, Clermont, Boisclair, MRC) have annotations burned into 2400×3150 raster images. Pure VLMs are strong readers of French notes/labels, but exhibit 20–50 px bounding-box drift and can miss tiny camp triangles or hatch ticks on dense pages.
- **Architecture:** `RT-DETR-L` or `YOLOv11-OBB` (oriented boxes) + optional lightweight hatch-tick segmentation mask, trained on 1024×1024 overlapping tiles of georeferenced map sheets.
- **Target Classes (8):** `camp_triangle`, `camp_tent`, `portage_icon`, `km_oval`, `access_icon`, `rapid_hatch_strip`, `leader_arrowhead_or_dot`, `north_arrow`.
- **How It Works With Neon XHigh:** M2 runs locally in ~0.2 s/sheet via ONNX and draws crisp numbered callout boxes (`#1`, `#2`, ...) onto the tiles passed to the Neon XHigh Extractor Agent—combining **sub-pixel geometric recall** with **deep semantic/French reading & leader-to-label linking**.

### Model M3 (Wave 3+): 1D Along-Channel Rapid & Drop Detector
- **Problem solved:** Pinpoints rapid start/end on silty, dark-green, cloudy, or tree-canopied rivers (and aligns Doré hand sketches in Wave 6).
- **Architecture:** Lightweight 1D Conv + Transformer sequence tagger operating on 5 m channel stations.
- **Inputs per 5 m station:** M1 whitewater probability, channel width, width constriction ratio, LiDAR/ArcticDEM elevation slope (`m/km`), local step drop (`m`), channel curvature, and GRHQ mapped rapid indicator.
- **Output:** Per-5m probability of `[flat, swift_R1_R2, rapid_R3_plus, ledge_or_fall]`.

### Model M4 (Conditional): Degraded Topo Grid Line Segmenter
- **Trigger condition:** Only trained if our generalized classical colour + Radon grid detector scores **< 95% automatic success** across Wave 2's B&W photocopies and pale-blue scans.
- **Architecture:** Compact UNet predicting horizontal & vertical grid line masks on skewed/creased/occluded scans.

---

## 2. Bridging Local Machine ↔ Google Colab (Storage Options)

Because local image chips and checkpoints should stay outside Git, our export scripts (`src/rivermaps/ml/export_dataset.py`) package every training dataset into **WebDataset `.tar` shards** (preventing Drive/filesystem slowdowns from tens of thousands of tiny files!). Supported sync backends:

| Option | Pros | Cons | Recommendation |
|---|---|---|---|
| **A. Hugging Face Hub (Private/Public Dataset + Model Repo, e.g. `benjene/river-map-ml`)** | Fastest `hf` CLI push/pull from both Linux & Colab; native versioned commits (`v1`, `v2`); 1-line Colab load; zero Drive FUSE throttling; generous free tier | Requires free HF token (`huggingface-cli login`) | **Recommended primary bridge** |
| **B. Google Drive (`MyDrive/river-map-ml/` via tarred shards)** | Zero new accounts if already using Colab; native `drive.mount()` | Must use `.tar` shards (never raw PNGs) and sync locally via `rclone` or manual upload | Good zero-account fallback |
| **C. GitHub Releases (`gh release upload`)** | Uses existing authenticated `gh` CLI right now | 2 GB per file limit; slightly clunky for frequent dataset iterations | Ideal for final public ONNX model weights! |

All notebooks in `notebooks/` accept a single `STORAGE_BACKEND = "hf" | "drive" | "release"` config cell at the top so either option works seamlessly.

---

## 3. Frozen Held-Out Benchmark & Promotion Gate

No Colab-trained model replaces a classical step or earlier model version unless it passes **all promotion criteria** on a **frozen 10-river held-out test suite** (never included in training folds!):

- **Held-out diversity requirement:** Covers blackwater canyon (Moisie subset), turquoise Gaspé gravel river, grey silty meander river, dark-green wide southern river, narrow tree-canopied creek (< 15 m), northern Nunavik tundra/braided river, and B&W/colour burned-in maps across Leduc, Faubert, Gagnon, Kovac, and Goutier.
- **Hard Promotion Criteria:**
  - **M1:** Higher water/sandbar/whitewater mIoU *and* fewer `channel_via` errors per 100 km than previous version, with zero regressions on Moisie Gold #1.
  - **M2:** ≥ 92% recall at IoU 0.5 on held-out map sheets across all major symbol classes and lower missed-feature rate in end-to-end extraction.
  - **M3:** Lower rapid start/end MAE (metres) than heuristic whitewater+LiDAR snapping on held-out rivers.

Every training cycle logs its dataset version, hyperparameters, benchmark metrics, and promote/reject decision in `docs/retrospectives/ml_cycle_NN.md`.
