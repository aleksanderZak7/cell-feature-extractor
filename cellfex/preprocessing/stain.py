import cv2
import staintools
import numpy as np
from pathlib import Path

from cellfex.constant import TARGET_PATH


class StainNormaliser:
    """Handles stain normalization of histopathological images using the Macenko method from the staintools library."""
    
    __slots__ = ("_normalizer",)


    def __init__(self) -> None:
        target: np.ndarray = staintools.read_image(str(TARGET_PATH))
        self._normalizer: staintools.StainNormalizer = staintools.StainNormalizer(method="macenko")
        self._normalizer.fit(target)


    def transform(self, img_path: Path, mask_path: Path, thresh: int = 128) -> np.ndarray | None:
        """Transform the input image by applying stain normalization. The transformation is only applied if the corresponding mask indicates the presence of cancer.

        Args:
            img_path (Path): Path to the input image tile.
            mask_path (Path): Path to the corresponding mask indicating cancer regions.
            thresh (int, optional): Threshold for considering pixels as cancer. Defaults to 128.

        Returns:
            np.ndarray | None: The normalized image or None if normalization fails.
        """
        tile_mask: np.ndarray | None = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if tile_mask is None or not np.any(tile_mask >= thresh):
            return None

        source: np.ndarray = staintools.read_image(str(img_path))
        out: np.ndarray | None = self._normalizer.transform(source)

        if out is None or not np.isfinite(out).all():
            return None

        return np.clip(out, 0, 255).astype(np.uint8, copy=False)