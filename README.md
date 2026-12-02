# cell-feature-extractor (`cellfex`)

Command-line tool for extracting **per-cell shape and texture (radiomic) features** from
H&E-stained histopathological image tiles. Cells are detected with
[StarDist](https://github.com/stardist/stardist) (`2D_versatile_he` model), restricted to
cancer tissue regions given by binary masks, and described by morphometric shape
descriptors and/or [PyRadiomics](https://pyradiomics.readthedocs.io/) texture features.
Results are written incrementally to a single CSV or Parquet table – one row per cell.

The tool was developed for an engineering thesis on predicting EGFR mutation status in lung
adenocarcinoma (TCGA-LUAD) from cell morphology and texture. In that work it processed
445 whole-slide images (≈871k tiles, >139M detected cells).

---

## How it works

For every tile in the input folder (processed sequentially):

1. **Tile filter + stain normalisation** – the tile is skipped if its mask contains no pixel
   ≥ 128 (no cancer tissue). Otherwise it is stain-normalised with the Macenko method
   (`staintools`) against the reference image `src/target.jpg`.
2. **Cell detection** – StarDist predicts star-convex polygons for all nuclei in the tile.
   The model is loaded once at start-up and reused for all tiles.
3. **Cancer flagging** – a cell is kept only if **all** pixels inside its contour have mask
   value ≥ 128 (cells lying on the tissue border are discarded).
4. **Optional PKL dump** – raw StarDist output (`coord`, `prob`, `cancer`) is saved per tile.
5. **Feature extraction** – shape and/or texture features are computed in parallel for all
   kept cells of the tile (`ProcessPoolExecutor`; the grayscale tile is passed to each worker
   once via the pool initializer, not with every task).
6. **Incremental export** – collected rows are flushed to disk every `--save-gap` processed tiles
   and after the last tile.

```
for tile in tiles:
    norm = normalize_stain(tile, mask)        # None -> no cancer tissue, skip
    cells = detect_cells(norm)                # StarDist
    cells = [c for c in cells if all(mask[c] >= 128)]
    parfor cell in cells:
        rows.append(extract_features(cell, tile))
    if flush_threshold_reached or last_tile:
        write_to_disk(rows)
```

---

## Requirements

- **Python 3.10** – [download Python 3.10.11](https://www.python.org/downloads/release/python-31011/) (other versions are not supported by the pinned TensorFlow / PyRadiomics stack)
- Windows or Linux
- CPU is sufficient; a CUDA-capable GPU, if available to TensorFlow, speeds up StarDist detection
- Internet access on the first run (the pretrained StarDist model is downloaded and cached)
- **Disk space** – output tables are wide and can be large (in the thesis: 0.1–35 GB of CSV per
  slide, ~2.4 TB in total with all texture variants enabled)

Main dependencies (pinned in `requirements.txt`): `stardist`, `csbdeep`, `tensorflow 2.13`,
`staintools` (+ `spams-bin`), `pyradiomics 3.0.1`, `SimpleITK`, `scikit-image`, `scikit-learn`,
`opencv-python`, `Pillow`, `pandas`, `pyarrow`.

---

## Installation

Install scripts create a virtual environment `.cellfex`, install the package with its dependencies
and then install PyRadiomics in a separate step. They require
[Python 3.10](https://www.python.org/downloads/release/python-31011/) to be installed and available
as `python3.10` (Linux) or via the `py -3.10` launcher (Windows).

**Linux**

```bash
chmod +x install-linux.sh
./install-linux.sh
source .cellfex/bin/activate
```

**Windows**

```bat
install-windows.bat
.\.cellfex\Scripts\activate
```

<details>
<summary>Manual installation</summary>

```bash
python3.10 -m venv .cellfex
source .cellfex/bin/activate          # Windows: .cellfex\Scripts\activate
pip install -e .
pip install pyradiomics==3.0.1 --no-build-isolation
```

PyRadiomics is installed separately with `--no-build-isolation` because it compiles C extensions
that need the already installed NumPy. With pip's default build isolation the build would run in a
temporary environment without NumPy and fail.
</details>

---

## Input data

```
tiles/                 masks/
├── tile_000.png       ├── tile_000.png
├── tile_001.png       ├── tile_001.png
└── ...                └── ...
```

- `--input` – folder with RGB tiles of one slide (H&E). In the thesis: 1024×1024 px at 40×.
- `--masks` – folder with cancer-region masks, **with the same file names as the tiles**.
  Masks are read as grayscale; pixels ≥ 128 mean cancer tissue. A mask of different size is
  resized (nearest neighbour) to the tile size.
- Only files with the extension given by `--input-format` (default `png`) are processed.

---

## Usage

```bash
cellfex -i <tiles_dir> -m <masks_dir> -o <output.csv> [options]
# or
python -m cellfex -i <tiles_dir> -m <masks_dir> -o <output.csv> [options]
```

Example used in the thesis (one run per slide, all other options default):

```bash
cellfex -i slides/TCGA-XX-XXXX/tiles \
        -m slides/TCGA-XX-XXXX/masks \
        -o results/TCGA-XX-XXXX.csv \
        --output-pkl results/pkl/TCGA-XX-XXXX
```

Shape features only, written to Parquet, with 16 workers:

```bash
cellfex -i tiles -m masks -o shape.parquet --no-texture --workers 16
```

Texture features only, a reduced configuration:

```bash
cellfex -i tiles -m masks -o texture.csv --no-shape \
        --features FOF GLCM --norms N --bits 8 --glcm-weights no_weighting
```

### Arguments

| Group | Argument | Description | Default |
|---|---|---|---|
| Paths | `-i, --input` | Folder with input image tiles | *required* |
| | `-m, --masks` | Folder with cancer-region masks (same file names as tiles) | *required* |
| | `-o, --output` | Output file; extension selects format: `.csv` or `.parquet` | *required* |
| | `--output-pkl DIR` | Folder for per-tile StarDist PKL files | not saved |
| I/O | `--input-format EXT` | Tile extension: `png`, `jpg`, `jpeg`, `tif`, `tiff`, `bmp` | `png` |
| | `--save-gap N` | Flush results to disk every N processed tiles | `16` |
| Performance | `--workers N` | Worker processes for per-cell feature extraction | `max(2, CPUs − 2)` |
| StarDist | `--prob-thresh` | Detection probability threshold | `0.34` |
| | `--nms-thresh` | Non-maximum suppression threshold | `0.30` |
| Features | `--no-shape` | Skip shape features | off |
| | `--no-texture` | Skip texture features | off |
| | `--features` | Texture groups: `FOF GLCM GLZSM GLRLM NGTDM GLDM` | all |
| Quantisation | `--norms` | Intensity normalisation before texture extraction (see below) | `D S M N` |
| | `--bits` | Quantisation bit depth(s), 1–8 | `8` |
| | `--distances` | GLCM / NGTDM distances | `1` |
| | `--glcm-weights` | Direction aggregation: `manhattan euclidean infinity no_weighting` | all |

`--no-shape` and `--no-texture` cannot be used together. Run `cellfex -h` for the full help.

**Normalisation types** (computed from pixels inside the cell mask, then quantised to `2^bits` levels):

| Code | Range used for scaling |
|---|---|
| `D` | none – fixed range 0–255 |
| `S` | mean ± 3·std |
| `M` | min – max |
| `N` | 0.1th – 99.9th percentile |

**Workers on SLURM** – if `--workers` is not given and `SLURM_CPUS_PER_TASK` is set, it is used
instead of the machine's CPU count, so the same command works locally and on a cluster node.

---

## Output

### Feature table (`--output`)

One row per cell detected inside cancer tissue. Columns:

- `file` – tile file name (without extension), `prob` – StarDist detection probability
- **Shape features** (unless `--no-shape`):
  - basic: `area`, `perimeter`, `centroid_row`, `centroid_col`, `extent`, `solidity`,
    `orientation`, `eccentricity`, `bbox_area`, `major_axis_length`, `minor_axis_length`,
    `pca_major_axis_length`, `pca_minor_axis_length`
  - moments: raw `m10 m01`, central `mu20 mu02 mu11`, normalised `nu20 nu02 nu11`, Hu `hu1`–`hu7`
  - shape coefficients: `C1`–`C5`, `C5_pca`, `C5_bbox`, `Malinowska`, `Shapeless`, `Roughness`,
    `Feret`, `Feret_pca`, `Feret_bbox`, `Blair-Bliss`, `Danielsson`, `Haralick`, `W7`
- **Texture features** (unless `--no-texture`), prefixed with `rad_`. The name encodes the variant:

  | Group | Column pattern | Example |
  |---|---|---|
  | FOF | `rad_<norm><bits>FOF<name>` | `rad_N8FOFEntropy` |
  | GLCM | `rad_<norm><bits>D<dist><weight>GLCM<name>` | `rad_S8D1manhattanGLCMContrast` |
  | GLZSM | `rad_<norm><bits>GLSZM<name>` | `rad_M8GLSZM...` |
  | GLRLM | `rad_<norm><bits><weight>GLRLM<name>` | `rad_D8euclideanGLRLM...` |
  | NGTDM | `rad_<norm><bits><dist>NGTDM<name>` | `rad_N81NGTDM...` |
  | GLDM | `rad_<norm><bits>GLDM<name>` | `rad_N8GLDM...` |

  The number of texture columns grows combinatorially with the chosen normalisations, bit depths,
  distances and weights – restrict them if you do not need all variants.

A cell can be located by `file` + `centroid_row`/`centroid_col` (pixel coordinates in the tile).

### StarDist PKL files (`--output-pkl`)

One `<tile_name>.pkl` per processed tile containing the StarDist `details` dict:
`coord` (polygon vertices, `(n_cells, 2, n_rays)`, y/x), `prob` and `cancer` (0/1 flag).
They allow re-running feature extraction or visualising detections without running the model again.

```python
import pickle
with open("tile_000.pkl", "rb") as fh:
    details = pickle.load(fh)
```

### Console output

The tool prints the number of tiles found and workers used, then a progress bar showing the
current stage of each tile (stain normalisation / StarDist detection / feature extraction) and the
number of all detected and cancer cells, a message after every flush, and finally the total
processing time.

---

## Notes and caveats

- **Existing CSV is appended to.** If the output CSV already exists, new rows are appended
  without a header. Remove it before re-running.
- **Parquet uses temporary chunks** (`chunk_*.parquet`) in the output file's folder, merged into
  the final file at the end. Do not point two simultaneous runs at the same output folder.
- `--distances` is treated as a range: `--distances 1 3` computes distances 1, 2 **and** 3.
- Texture features are computed on the **original** (not stain-normalised) tile converted to
  grayscale; stain normalisation is used only for detection.
- Tiles for which stain normalisation fails (e.g. almost empty tiles) are skipped.
- Runtime is substantial on whole-slide scale (3–9 days per slide on a cluster node in the thesis,
  with all texture variants enabled).

---

## Project structure

```
cellfex/
├── __main__.py                 # entry point: parses args, builds Pipeline + ResultExporter
├── constant.py                 # path to the stain-normalisation reference image
├── cli/argument_handler.py     # argparse facade with validation
├── core/
│   ├── pipeline.py             # per-tile loop: normalise -> detect -> extract -> flush
│   ├── worker.py               # process-pool initializer and task wrapper
│   └── cell_processor.py       # per-cell mask building, calls shape / texture
├── detection/stardist_detector.py   # StarDist model + cancer-region flagging
├── preprocessing/
│   ├── stain.py                # Macenko stain normalisation (staintools)
│   └── image_norm_quant.py     # intensity normalisation + quantisation for radiomics
├── features/
│   ├── shape.py                # shape descriptors
│   ├── texture.py              # texture entry point (adds rad_ prefix)
│   └── radiomic_features.py    # PyRadiomics wrapper, iterates over variants
└── io/result_exporter.py       # incremental CSV / Parquet writer
src/target.jpg                  # reference tile for stain normalisation
```

---

## License

MIT – see [LICENSE](LICENSE).
