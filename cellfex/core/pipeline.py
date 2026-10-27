import cv2
import pickle
import numpy as np
from tqdm import tqdm
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

from cellfex.io.result_exporter import ResultExporter
from cellfex.preprocessing.stain import StainNormaliser
from cellfex.core.worker import init_worker, task_wrapper
from cellfex.detection.stardist_detector import CellDetector


class Pipeline:
    """Main processing pipeline for cell feature extraction. For each tile:
    1) Stain normalisation (skips tiles without cancer)
    2) StarDist detection + cancer flagging
    3) Optional PKL save of StarDist details (coord, prob)
    4) Per-cell feature extraction (parallel, this tile)
    5) Incremental flush to disk every N tiles (configurable)
    """
    
    __slots__ = ("_workers", "_save_gap", "_input_path", "_masks_path", "_input_format", "_output_pkl", "_nms_thresh", "_prob_thresh", "_compute_shape",
                 "_compute_texture", "_feat_cfg", "_exporter", "_detector", "_normaliser")

    def __init__(self, input_path: Path, masks_path: Path, input_format: str, exporter: ResultExporter, output_pkl: Path | None = None, workers: int = 2, prob_thresh: float = 0.34, 
                 nms_thresh: float = 0.30, compute_shape: bool = True, compute_texture: bool = True, feat_cfg: dict[str, list] | None = None, save_gap: int = 16) -> None:
        """Initialise pipeline with paths, parameters and components. Creates output PKL directory if needed.

        Args:
            input_path (Path): Input directory containing image tiles.
            masks_path (Path): Directory containing cancer region masks (same filenames as input).
            input_format (str): Image file extension for input tiles (e.g., "png").
            exporter (ResultExporter): Initialized ResultExporter instance for output handling.
            output_pkl (Path | None, optional): Path to save intermediate results. Defaults to None.
            workers (int, optional): Number of worker processes for parallel processing. Defaults to 2.
            prob_thresh (float, optional): Probability threshold for cell detection. Defaults to 0.34.
            nms_thresh (float, optional): Non-Maximum Suppression threshold for cell detection. Defaults to 0.30.
            compute_shape (bool, optional): Whether to compute shape features for each cell. Defaults to True.
            compute_texture (bool, optional): Whether to compute texture features for each cell. Defaults to True.
            feat_cfg (dict[str, list] | None, optional): Configuration for feature extraction. Defaults to None.
            save_gap (int, optional): Frequency of saving intermediate results. Defaults to 16.
        """
        self._workers: int = workers
        self._save_gap: int = save_gap
        self._input_path: Path = input_path
        self._masks_path: Path = masks_path
        self._input_format: str = input_format
        self._output_pkl: Path | None = output_pkl
        
        self._nms_thresh: float = nms_thresh
        self._prob_thresh: float = prob_thresh
        self._compute_shape: bool = compute_shape
        self._compute_texture: bool = compute_texture
        self._feat_cfg: dict[str, list] = feat_cfg or {}

        self._exporter: ResultExporter = exporter
        self._detector: CellDetector = CellDetector()
        self._normaliser: StainNormaliser = StainNormaliser()

        if self._output_pkl is not None:
            self._output_pkl.mkdir(parents=True, exist_ok=True)


    def run(self) -> None:
        """Main pipeline loop: iterate tiles, process and flush results every N tiles."""
        image_list: list[Path]= sorted(self._input_path.glob(f"*{self._input_format}"))
        
        processed: int = 0
        total: int = len(image_list)
        pending: list[dict[str, str | float]] = []
        tqdm.write(f"[INFO] Tiles found : {total}\n[INFO] Workers/tile: {self._workers}\n")
        
        with tqdm(total=total, desc="Tiles", unit="img", dynamic_ncols=True, position=0, leave=True) as pbar:
            for i, img_path in enumerate(image_list):
                mask_path: Path = self._masks_path / img_path.name

                # -- Filter 1: stain normalisation (skips tiles without cancer) --
                pbar.set_postfix_str(f"{img_path.name} | stain normalisation")
                img_norm: np.ndarray | None = self._normaliser.transform(img_path, mask_path)
                if img_norm is not None:
                    # -- Filter 2: load original for grayscale --
                    processed += 1
                    img_h, img_w = img_norm.shape[:2]
                    img_gray: np.ndarray = cv2.cvtColor(cv2.imread(str(img_path), cv2.IMREAD_COLOR), cv2.COLOR_BGR2GRAY)

                    # -- StarDist detection + cancer flagging --
                    pbar.set_postfix_str(f"{img_path.name} | stardist detection")
                    details: dict = self._detector.predict(img_norm, mask_path, self._prob_thresh, self._nms_thresh)

                    # -- Optional PKL save --
                    if self._output_pkl is not None:
                        pbar.set_postfix_str(f"{img_path.name} | saving PKL file")
                        pkl_file: Path = self._output_pkl / f"{img_path.stem}.pkl"
                        with pkl_file.open("wb") as fh:
                            pickle.dump(details, fh)

                    # -- Per-cell feature extraction (parallel, this tile) --
                    pbar.set_postfix_str(f"{img_path.name} | feature extraction")
                    cell_rows: list[dict[str, str | float]] = self._process_cells(details, img_path.stem, img_h, img_w, img_gray, pbar)
                        
                    pending.extend(cell_rows)
                    n_cells: int = len(details["coord"])
                    n_cancer: int = int(details["cancer"].sum())
                    pbar.set_postfix_str(f"{img_path.name} | cells={n_cells} cancer={n_cancer} feats={len(cell_rows)}")
                
                else:
                    pbar.set_postfix_str(f"{img_path.name} | skipped (cancer not detected)")

                # -- Incremental flush --
                if processed > 0 and ((processed % self._save_gap == 0) or (i + 1 == total)):
                    self._exporter.flush(pending)
                    pending.clear()
                    tqdm.write(f"[INFO] Flushed - seen {i + 1}/{total}, processed {processed}")
                
                pbar.update()

        self._exporter.close()
        tqdm.write(f"\n[DONE] Processed {processed}/{total} tiles.")


    def _process_cells(self, details: dict, file_name: str, img_h: int, img_w: int, img_gray: np.ndarray, pbar: tqdm) -> list[dict[str, str | float]]:
        """Process each detected cell in the tile in parallel, extracting features as configured. Uses ProcessPoolExecutor for parallelism.

        Args:
            details (dict): StarDist output details containing "prob", "coord", and "cancer" arrays.
            file_name (str): Stem of the image filename, used for result association.
            img_h (int): Height of the image tile, needed for worker initialization.
            img_w (int): Width of the image tile, needed for worker initialization.
            img_gray (np.ndarray): Grayscale version of the original image, needed for worker initialization.
            pbar (tqdm): Progress bar instance for updating status.

        Returns:
            list[dict[str, str | float]]: List of dictionaries containing extracted features for each cell, ready for export.
        """
        prob_list: np.ndarray = details["prob"]
        coord_list: np.ndarray = details["coord"]
        cancer_flags: np.ndarray = details["cancer"]

        tasks: list[tuple[str, int, float, np.ndarray, bool, bool, dict[str, list]]] = [
            (file_name, j, float(prob_list[j]), coord_list[j], self._compute_shape, self._compute_texture, self._feat_cfg) 
            for j in range(len(coord_list)) if cancer_flags[j]
        ]

        if not tasks:
            return []

        total: int = len(tasks)
        results: list[dict[str, str | float]] = []
        with ProcessPoolExecutor(max_workers=self._workers, initializer=init_worker, initargs=(img_h, img_w, img_gray)) as pool:
            futures = [pool.submit(task_wrapper, t) for t in tasks]

            for done, future in enumerate(as_completed(futures), 1):
                try:
                    out = future.result()
                    if out is not None:
                        results.append(out)
                except Exception as exc:
                    tqdm.write(f"[WARNING] Cell task failed: {exc}")
                    
                pbar.set_postfix_str(f"{file_name} | cells: {done}/{total}")

        return results