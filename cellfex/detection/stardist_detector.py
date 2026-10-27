import numpy as np
from PIL import Image
from pathlib import Path
from skimage.draw import polygon
from csbdeep.utils import normalize
from stardist.models import StarDist2D


class CellDetector:
    """Cell detection using StarDist with a pretrained model."""
    MODEL_NAME: str = "2D_versatile_he"

    __slots__ = ("_model",)


    def __init__(self) -> None:
        print(f"[INFO] Loading StarDist model: {self.MODEL_NAME}")
        self._model: StarDist2D = StarDist2D.from_pretrained(self.MODEL_NAME)  # type: ignore


    def predict(self, img_rgb: np.ndarray, mask_path: Path, prob_thresh: float = 0.34, nms_thresh: float = 0.30) -> dict:
        """Predict cell instances in the input RGB image tile, flagging those within cancer regions defined by the mask. Returns a dictionary with StarDist details and cancer flags.

        Args:
            img_rgb (np.ndarray): Input RGB image tile as a NumPy array.
            mask_path (Path): Path to the corresponding cancer region mask (same filename as input tile).
            prob_thresh (float, optional): StarDist probability threshold. Defaults to 0.34.
            nms_thresh (float, optional): Non-maximum suppression threshold. Defaults to 0.30.

        Returns:
            dict: A dictionary containing the predicted cell instances and their associated features.
        """
        img_norm = normalize(img_rgb, 1, 99.8, axis=(0, 1))
        
        img_h, img_w = img_norm.shape[:2]
        _, details = self._model.predict_instances(img_norm, prob_thresh=prob_thresh, nms_thresh=nms_thresh) # type: ignore

        details["cancer"] = self._flag_cells_in_tissue(details["coord"], mask_path, img_h, img_w) # type: ignore

        return details  # type: ignore


    @staticmethod
    def _flag_cells_in_tissue(coord: np.ndarray, mask_path: Path, img_h: int, img_w: int, thresh: int = 128) -> np.ndarray:
        """Flag detected cells as lying entirely within the tissue area (1) or not (0).

        Args:
            coord (np.ndarray): Array of cell contour coordinates from StarDist.
            mask_path (Path): Path to the tissue mask (same filename as input tile).
            img_h (int): Height of the input image tile.
            img_w (int): Width of the input image tile.
            thresh (int, optional): Threshold for considering a pixel as part of a cancer region. Defaults to 128.

        Returns:
            np.ndarray: Array of flags, 1 if the cell lies entirely within tissue, 0 otherwise.
        """
        cancer_mask: np.ndarray = np.array(Image.open(mask_path).convert('L').resize((img_w, img_h), resample=Image.NEAREST))  # type: ignore

        in_tissue_flags: list[int] = []
        for contour in coord:
            poly: np.ndarray = np.squeeze(contour).T        # -> (N, 2) yx
            poly[:, 0] = np.clip(poly[:, 0], 0, img_h - 1)  # y
            poly[:, 1] = np.clip(poly[:, 1], 0, img_w - 1)  # x

            rr, cc = polygon(poly[:, 0], poly[:, 1], shape=(img_h, img_w))  # type: ignore
            if rr.size == 0:
                in_tissue_flags.append(0)
                continue

            in_tissue_flags.append(1 if np.all(cancer_mask[rr, cc] >= thresh) else 0)

        return np.array(in_tissue_flags, dtype=np.uint8)