import numpy as np

from cellfex.features.radiomic_features import RadiomicFeatures


DEFAULT_BITS: list[int] = [8]
DEFAULT_DISTANCES: list[int] = [1]
ALL_NORMS: list[str] = ["N", "D", "M", "S"]
ALL_FEATURES: list[str] = ["FOF", "GLCM", "GLZSM", "GLRLM", "NGTDM", "GLDM", "GRAD"]
ALL_GLCM_WEIGHTS: list[str | None] = ["manhattan", "euclidean", "infinity", "no_weighting", None]


def compute_texture(*, img_gray: np.ndarray, single_mask: np.ndarray, cell_id: str, features: list[str] | None = None, norms: list[str] | None = None, 
                    bits: list[int] | None = None, distances: list[int] | None = None, glcm_weights: list[str | None] | None = None) -> dict[str, float]:
    """Compute texture (radiomic) features for a single detected cell instance.

    Args:
        img_gray (np.ndarray): Grayscale image tile containing the cell instance (same shape as single_mask).
        single_mask (np.ndarray): Binary mask of the cell instance (same shape as img_gray, with 1s for the cell pixels and 0s elsewhere).
        cell_id (str): Unique identifier for the cell instance (e.g., "filename_cell1").
        features (list[str] | None, optional): List of texture features to compute. Defaults to None.
        norms (list[str] | None, optional): List of normalization methods to use. Defaults to None.
        bits (list[int] | None, optional): List of bit depths to use. Defaults to None.
        distances (list[int] | None, optional): List of distances to use. Defaults to None.
        glcm_weights (list[str  |  None] | None, optional): List of GLCM weights to use. Defaults to None.

    Returns:
        dict[str, float]: A dictionary containing the computed texture features, with keys prefixed by "rad_".
    """
    mask_c: np.ndarray = np.ascontiguousarray(single_mask, dtype=np.uint8)
    img_gray_c: np.ndarray = np.ascontiguousarray(img_gray, dtype=np.uint8)

    rf = RadiomicFeatures(None, features=features or ALL_FEATURES, normalizations=norms or ALL_NORMS, bits=bits or DEFAULT_BITS, 
                               distances=distances or DEFAULT_DISTANCES, glcm_weights=glcm_weights or ALL_GLCM_WEIGHTS)

    result: dict[str, float] | None = rf.add_image(cell_id, img_gray_c, mask_c)
    if result is None:
        return {}

    return {f"rad_{k}": float(v) for k, v in result.items()}