import numpy as np
from cellfex.core.cell_processor import process_cell

# -- Per-worker shared state --
_IMG_H: int | None = None
_IMG_W: int | None = None
_IMG_GRAY: np.ndarray | None = None


def init_worker(img_h: int, img_w: int, img_gray: np.ndarray) -> None:
    """Initialize global variables for this worker process. 

    Args:
        img_h (int): Height of the image tile, needed for worker initialization.
        img_w (int): Width of the image tile, needed for worker initialization.
        img_gray (np.ndarray): Grayscale version of the original image, needed for worker initialization.
    """
    global _IMG_H, _IMG_W, _IMG_GRAY
    _IMG_H = img_h
    _IMG_W = img_w
    _IMG_GRAY = img_gray


def task_wrapper(args: tuple[str, int, float, np.ndarray, bool, bool, dict[str, list]]) -> dict[str, str | float] | None:
    """Wrapper function for processing a single cell, designed for use with multiprocessing. Unpacks arguments, calls the cell processing function, and returns results.

    Args:
        args (tuple[str, int, float, np.ndarray, bool, bool, dict[str, list]]): A tuple containing:
            - file_name (str): Name of the image file being processed.
            - j (int): Cell index within the image.
            - prob (float): StarDist probability score for the cell.
            - contour_raw (np.ndarray): Raw contour coordinates of the detected cell.
            - compute_shape (bool): Whether to compute shape features for this cell.
            - compute_texture (bool): Whether to compute texture features for this cell.
            - feat_cfg (dict[str, list]): Configuration for feature extraction.

    Returns:
        dict[str, str | float] | None: A dictionary of computed features for the cell, or None if processing failed.
    """
    global _IMG_H, _IMG_W, _IMG_GRAY
    file_name, j, prob, contour_raw, compute_shape, compute_texture, feat_cfg = args
    return process_cell(file_name, j, prob, contour_raw, _IMG_H, _IMG_W, _IMG_GRAY, compute_shape, compute_texture, feat_cfg)