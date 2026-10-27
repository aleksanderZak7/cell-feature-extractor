import numpy as np
from skimage.draw import polygon
from skimage.measure import label, regionprops

from cellfex.features.shape import compute_shape as _compute_shape
from cellfex.features.texture import compute_texture as _compute_texture


def process_cell(file_name: str, cell_idx: int, prob: float, contour_raw: np.ndarray, img_h: int | None, img_w: int | None, img_gray: np.ndarray | None, 
                 compute_shape: bool = True, compute_texture: bool = True, feat_cfg: dict[str, list] | None = None) -> dict[str, str | float] | None:
    """ Process a single detected cell to compute shape and/or texture features.

    Args:
        file_name (str): Filename of the source image tile (without path).
        cell_idx (int): Index of the cell in the current image tile.
        prob (float): StarDist probability score for the detected cell (confidence). Used for filtering and as a feature in the output.
        contour_raw (np.ndarray): Raw contour coordinates of the detected cell (shape: (N, 2) or (1, N, 2)). Expected in (y, x) order.
        img_h (int | None): Height of the source image tile. Required to build the binary mask. If None, shape features cannot be computed.
        img_w (int | None): Width of the source image tile. Required to build the binary mask. If None, shape features cannot be computed.
        img_gray (np.ndarray | None): Grayscale version of the source image tile. Required for texture feature computation. If None, texture features cannot be computed.
        compute_shape (bool, optional): Whether to compute shape features. Defaults to True.
        compute_texture (bool, optional): Whether to compute texture features. Defaults to True.
        feat_cfg (dict[str, list] | None, optional): Configuration for feature computation. Defaults to None.

    Returns:
        dict[str, str | float] | None: A dictionary containing computed features for the cell, including at least 'file' and 'prob'. 
        Returns None if processing fails (e.g., invalid contour, missing image data).
    """
    if img_h is None or img_w is None or img_gray is None:
        return None

    # -- Build binary mask --
    contour = np.squeeze(contour_raw).T # -> (N, 2) yx
    contour[:, 0] = np.clip(contour[:, 0], 0, img_h - 1)
    contour[:, 1] = np.clip(contour[:, 1], 0, img_w - 1)

    rr, cc = polygon(contour[:, 0], contour[:, 1], shape=(img_h, img_w))
    if rr.size == 0:
        return None

    single_mask: np.ndarray = np.zeros((img_h, img_w), dtype=np.uint8, order="C")
    single_mask[rr, cc] = 1

    props: list = regionprops(label(single_mask))
    if not props:
        return None

    prop = props[0]
    result: dict[str, str | float] = {}
    cfg:  dict[str, list] = feat_cfg or {}
    cell_id: str = f"{file_name}_{cell_idx}"

    if compute_shape:
        result.update(_compute_shape(prop=prop, single_mask=single_mask, contour_yx=contour, file_name=file_name, prob=prob))

    if compute_texture:
        result.update(_compute_texture(img_gray=img_gray, single_mask=single_mask, cell_id=cell_id, features=cfg.get("features"), 
                                       norms=cfg.get("norms"), bits=cfg.get("bits"), distances=cfg.get("distances"), glcm_weights=cfg.get("glcm_weights")))

    result.setdefault("prob", prob)
    result.setdefault("file", file_name)

    return result if result else None