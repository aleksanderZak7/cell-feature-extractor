import numpy as np


class ImageNormQuant:
    """Handles normalization and quantization of images for feature extraction. Supports different normalization strategies and quantization to a specified number of bytes."""
    
    __slots__ = ('_type', '_bytes', '_image', 'values_in_roi')
    
    NORMALIZATIONS: list[str] = [
        'D', # no normalization
        'S', # mean +/- 3std
        'M', # min - max
        'N']


    def __init__(self, type: str, bytes: int) -> None:
        """Initialize the normalizer and quantizer.

        Args:
            type (str): Normalization type. D=none, S=mean±3std, M=min-max, N=percentile.
            bytes (int): Number of bytes for quantization (1-8).

        Raises:
            ValueError: If an invalid normalization type is provided or if bytes is not in the 1-8 range.
        """
        if type in self.NORMALIZATIONS:
            self._type = type
        else:
            raise ValueError(f"{type} does not belong to valid normalization types!")

        if bytes < 1 or bytes > 8:
            raise ValueError(f"{bytes} should be in 1 - 8 range!")
        else:
            self._bytes = bytes


    def _normalize(self, min: float, max: float) -> np.ndarray:
        """Normalize the image to the 0-255 range based on the provided min and max, then quantize to the specified number of bytes.

        Args:
            min (float): Minimum intensity value for normalization.
            max (float): Maximum intensity value for normalization.

        Returns:
            np.ndarray: Normalized and quantized image.
        """
        self._image = (self._image - min) / (max - min + 1)
        self._image = np.power(2, self._bytes) * self._image
        self._image = self._image.astype(int)
        return self._image


    def _mean_std_normalization(self) -> np.ndarray:
        """Calculate mean and standard deviation from the values in the region of interest (ROI) and normalize to mean ± 3*std."""
        avg: float = float(np.mean(self.values_in_roi))
        std: float = float(np.std(self.values_in_roi))

        min: float = avg - 3 * std
        max: float = avg + 3 * std
        return self._normalize(min, max)


    def _min_max_normalization(self) -> np.ndarray:
        """Normalize the image to the 0-255 range based on the minimum and maximum values in the region of interest (ROI)."""
        min: int = np.min(self.values_in_roi)
        max: int = np.max(self.values_in_roi)
        return self._normalize(min, max)


    def _percentile_normalization(self) -> np.ndarray:
        """Normalize the image to the 0-255 range based on the 0.1 and 99.9 percentiles of the values in the region of interest (ROI) to reduce the influence of outliers."""
        pixel_no: int = len(self.values_in_roi)
        hist: tuple[np.ndarray, np.ndarray] = np.histogram(self.values_in_roi, bins=256)
        promile: int = np.ceil(pixel_no/1000)

        prev: int = 0
        for val in range(256):
            prev += hist[0][val]
            if prev > promile:
                min: int = val
                break

        prev = 0
        for val in range(255, -1, -1):
            prev += hist[0][val]
            if prev > promile:
                max: int = val
                break
        return self._normalize(min, max) # type: ignore


    def normalize(self, image: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
        """Normalize the image based on the specified normalization type and quantize it to the specified number of bytes. If a mask is provided, only the pixel values within the masked region are considered for calculating normalization parameters.

        Args:
            image (np.ndarray): Input image to be normalized and quantized.
            mask (np.ndarray | None, optional): Mask to define the region of interest. Defaults to None.

        Raises:
            Exception: If an invalid normalization type is set.

        Returns:
            np.ndarray: Normalized and quantized image.
        """
        self._image: np.ndarray = image

        if self._type == 'D':
            return self._normalize(0, 255)

        if mask is not None:
            self.values_in_roi = self._image[mask > 0]
        else:
            self.values_in_roi = np.ravel(self._image)

        if self._type == 'S':
            return self._mean_std_normalization()
        
        if self._type == 'M':
            return self._min_max_normalization()
        
        if self._type == 'N':
            return self._percentile_normalization()
        
        raise Exception(f"Invalid normalization type: {self._type}!")