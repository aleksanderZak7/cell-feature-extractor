import numpy as np
from sklearn.decomposition import PCA
from skimage.measure import moments, moments_central, moments_normalized, moments_hu


def _pca_axes(contour_yx: np.ndarray) -> tuple[float, float]:
    """Compute cell axes lengths using PCA on the contour points. Returns the lengths of the major and minor axes (D1, D2) in the original image space.

    Args:
        contour_yx (np.ndarray): Contour points of the cell in (row, col) format.

    Returns:
        tuple[float, float]: Lengths of the major and minor axes (D1, D2) in the original image space.
    """
    pts_xy: np.ndarray = np.column_stack((contour_yx[:, 1], contour_yx[:, 0])).astype(np.float32, copy=False)

    pca = PCA(n_components=2)
    proj: np.ndarray = pca.fit_transform(pts_xy)
    D1: float = float(proj[:, 0].max() - proj[:, 0].min())
    D2: float = float(proj[:, 1].max() - proj[:, 1].min())
    return D1, D2


def compute_shape(*, prop, single_mask: np.ndarray, contour_yx:  np.ndarray, file_name: str, prob: float) -> dict[str, str | float]:
    """Compute shape features for a single detected cell instance.

    Args:
        prop: skimage regionprops object for the cell instance.
        single_mask (np.ndarray): Binary mask of the cell instance (same shape as input image tile, with 1s for the cell pixels and 0s elsewhere).
        contour_yx (np.ndarray): Contour points of the cell in (row, col) format.
        file_name (str): Name of the input file.
        prob (float): Probability score for the cell instance.

    Returns:
        dict[str, str | float]: A dictionary containing the computed shape features.
    """
    A: float = prop.area
    P: float = prop.perimeter
    centroid: tuple[float, float] = prop.centroid

    # -- Moments --
    m  = moments(single_mask)
    mu = moments_central(single_mask, center=centroid)
    nu = moments_normalized(mu)
    hu = moments_hu(nu)

    # -- Bounding box --
    bbox = prop.bbox
    bbox_h = bbox[2] - bbox[0]
    bbox_w = bbox[3] - bbox[1]

    # -- Axis lengths --
    D1: float = prop.major_axis_length
    D2: float = prop.minor_axis_length
    D1_pca, D2_pca = _pca_axes(contour_yx)

    # -- Distances: interior pixels -> nearest contour point --
    obj_coords: np.ndarray = np.argwhere(single_mask == 1).astype(float)
    contour_float: np.ndarray = contour_yx.astype(float)
    dists: np.ndarray = np.linalg.norm(obj_coords[:, None, :] - contour_float[None, :, :], axis=2)
    shortest_dists: np.ndarray = dists.min(axis=1)

    # -- Distances: contour points -> centroid --
    cy, cx = centroid
    center_dists: np.ndarray = np.sqrt((contour_float[:, 1] - cx) ** 2 + (contour_float[:, 0] - cy) ** 2)

    return {
        "file": file_name,
        "prob": prob,

        # -- Basic descriptors --
        "area":              A,
        "perimeter":         P,
        "centroid_row":      cy,
        "centroid_col":      cx,
        "extent":            prop.extent,
        "major_axis_length": D1,
        "minor_axis_length": D2,
        "pca_major_axis_length": D1_pca,
        "pca_minor_axis_length": D2_pca,
        "solidity":          prop.solidity,
        "orientation":       prop.orientation,
        "eccentricity":      prop.eccentricity,
        "bbox_area":         bbox_h * bbox_w,

        # -- Raw moments --
        "m10": m[1, 0],
        "m01": m[0, 1],

        # -- Central moments --
        "mu20": mu[2, 0],
        "mu02": mu[0, 2],
        "mu11": mu[1, 1],

        # -- Normalised central moments --
        "nu20": nu[2, 0],
        "nu02": nu[0, 2],
        "nu11": nu[1, 1],

        # -- Hu invariants --
        "hu1": hu[0], "hu2": hu[1], "hu3": hu[2], "hu4": hu[3],
        "hu5": hu[4], "hu6": hu[5], "hu7": hu[6],

        # -- Shape coefficients --
        "C1":         (4 * np.pi * A) / P ** 2,
        "C2":         P ** 2 / A,
        "C3":         (2 * np.pi * A) / P,
        "Malinowska": (P / (2 * np.sqrt(np.pi * A))) - 1,
        "Shapeless":  P ** 2 / (4 * np.pi * A),
        "C4":         P / np.pi,

        "C5":    (D1 * D2) / P,
        "C5_pca":    (D1_pca * D2_pca) / P,
        "C5_bbox":   (bbox_h * bbox_w) / P,
        "Roughness": 2 * np.sqrt(A / np.pi),

        "Feret":  D1 / D2,
        "Feret_pca":  D1_pca / D2_pca,
        "Feret_bbox": max(bbox_h, bbox_w) / min(bbox_h, bbox_w),

        "Blair-Bliss": A / np.sqrt(2 * np.pi * np.sum(shortest_dists ** 2)),
        "Danielsson":  A ** 3 / np.sum(shortest_dists) ** 2,
        "Haralick":    np.sqrt(center_dists.sum() ** 2 / (P * (center_dists ** 2).sum() - 1)),
        "W7": center_dists.min() / center_dists.max(),
    }