import os
import scipy
import SimpleITK
import radiomics
import numpy as np
from typing import TextIO

from cellfex.preprocessing.image_norm_quant import ImageNormQuant


class RadiomicFeatures:
    """Class for computing radiomic features from detected cell ROIs, with support for various feature types, normalizations, bit depths, and GLCM parameters."""
    
    __slots__ = ("_file", "_distance_min", "_distance_max", "_glcm_weights", "_header", "_mask", "_roi")
    
    NORMALIZATIONS: dict[str, bool] = {'D': False, 'N': False, 'M': False, 'S': False}
    BITS:           dict[int, bool] = {1: False, 2: False, 3: False, 4: False, 5: False, 6: False, 7: False, 8: False}
    FEATURES_PARAMS: dict[str, int] = {'FOF': 19, 'GLCM': 23, 'GLZSM': 14, 'GLRLM': 16, 'NGTDM': 5, 'GLDM': 14, 'GRAD': 5}
    FEATURES:       dict[str, bool] = {'FOF': False, 'GLCM': False, 'GLZSM': False, 'GLRLM': False, 'NGTDM': False, 'GLDM': False, 'GRAD': False}


    def _init_dictionaries(self, features: list[str], normalizations: list[str], bits: list[int], distances: list[int], glcm_weights: list[str | None] | None = None) -> None:
        """Initialize the feature, normalization, bit depth, distance, and GLCM weighting configurations based on user input.

        Args:
            features (list[str]): List of feature groups to compute (e.g., FOF, GLCM, etc.).
            normalizations (list[str]): List of intensity normalization types to apply (D, N, M, S).
            bits (list[int]): List of quantization bit depths to use for texture features.
            distances (list[int]): List of GLCM co-occurrence distances to compute.
            glcm_weights (list[str | None] | None, optional): List of GLCM weighting methods to use. Defaults to None.

        Raises:
            Exception: If an invalid feature group, normalization type, bit depth, or GLCM weighting method is provided.
            Exception: If the specified GLCM distances are invalid (e.g., negative or non-integer).
            Exception: If the specified GLCM weighting methods are not among the allowed choices.
            Exception: If no valid features, normalizations, or bit depths are selected.
        """
        for item in features:
            if item in self.FEATURES:
                self.FEATURES[item] = True
            else:
                raise Exception(f"{item} does not belong to valid feature names")

        for norm in normalizations:
            if norm in self.NORMALIZATIONS:
                self.NORMALIZATIONS[norm] = True
            else:
                raise Exception(f"{norm} is not supported normalization type")

        for bit in bits:
            if bit in self.BITS:
                self.BITS[bit] = True
            else:
                raise Exception(f"{bit} is not supported number of bytes")

        self._distance_min = np.min(distances)
        self._distance_max = np.max(distances) + 1
        
        _valid: set[str | None] = {"manhattan", "euclidean", "infinity", "no_weighting", None}
        if glcm_weights is None:
            self._glcm_weights: list[str | None] = ["manhattan", "euclidean", "infinity", "no_weighting", None]
        else:
            invalid: list[str | None] = [w for w in glcm_weights if w not in _valid]
            if invalid:
                raise Exception(f"{invalid} are not valid glcm_weights values!")
            self._glcm_weights: list[str | None] = glcm_weights


    def __init__(self, output_path: str | None, features: list[str], normalizations: list[str], bits: list[int], distances: list[int], glcm_weights: list[str | None] | None = None) -> None:
        """Initialize the RadiomicFeatures class, setting up the output file if specified and configuring the feature extraction parameters.

        Args:
            output_path (str | None): Path to the output file for saving features. If None, features will not be saved to disk.
            features (list[str]): List of feature groups to compute (e.g., FOF, GLCM, etc.).
            normalizations (list[str]): List of intensity normalization types to apply (D, N, M, S).
            bits (list[int]): List of quantization bit depths to use for texture features.
            distances (list[int]): List of GLCM co-occurrence distances to compute.
            glcm_weights (list[str  |  None] | None, optional): List of GLCM weighting methods to use. Defaults to None.
            
        Raises:
            Exception: If the output path already exists, to prevent overwriting existing data.
        """
        if output_path is not None:
            if os.path.exists(output_path):
                raise Exception(f"This path exists {output_path}. I cannot overwrite!")
            self._file: TextIO | None = open(output_path, 'w')
            self._file.write('File, ')
        else:
            self._file: TextIO | None = None

        self._init_dictionaries(features, normalizations, bits, distances, glcm_weights)
        self._header: bool = True


    def __del__(self) -> None:
        """Ensure that the output file is properly closed when the RadiomicFeatures object is deleted."""
        if self._file is not None:
            self._file.close()


    def add_image(self, image_name: str, roi: np.ndarray, mask: np.ndarray | None = None) -> dict[str, float] | None:
        """Add an image to the feature extraction pipeline.

        Args:
            image_name (str): The name of the image.
            roi (np.ndarray): The region of interest in the image.
            mask (np.ndarray | None, optional): A mask for the region of interest. Defaults to None.

        Returns:
            dict[str, float] | None: A dictionary containing the computed features or None if no features are computed.
        """
        try:
            results: dict[str, float] = {}
            
            for byte_key, byte_val in self.BITS.items():
                if not byte_val:
                    continue
                for norm_key, norm_val in self.NORMALIZATIONS.items():
                    if not norm_val:
                        continue

                    inq: ImageNormQuant = ImageNormQuant(norm_key, byte_key)
                    self._roi: np.ndarray =  inq.normalize(roi.copy(), mask)
                    prefix: str = norm_key + str(byte_key)

                    self._mask = mask

                    if self.FEATURES['GRAD']:
                        grad = self._gradient_map_features(prefix)
                        results.update(grad)

                    if not mask is None:
                        self._mask = SimpleITK.GetImageFromArray(mask)
                    else:
                        self._mask = SimpleITK.GetImageFromArray(np.ones(self._roi.shape[:2], dtype=int)) # type: ignore
                    self._roi = SimpleITK.GetImageFromArray(self._roi) # type: ignore

                    if self.FEATURES['FOF']:
                        try:
                            fof: dict[str, float] = self._first_order_features(prefix)
                            results.update(fof)
                        except IndexError as err:
                            print(f"FOF: {err}")

                    if self.FEATURES['GLCM']:
                        try:
                            for distances in range(self._distance_min,self._distance_max):
                                for weightingNorm in self._glcm_weights:
                                    for symmetricalGLCM in [True]:
                                        tmp_dict: dict[str, str | int | None] = {'weightingNorm': weightingNorm, 'distances': distances, 'symmetricalGLCM': symmetricalGLCM}
                                        
                                        glcm: dict[str, float] = self._gray_level_cooccurrence_matrix(prefix + 'D' + str(distances) + weightingNorm 
                                                        if weightingNorm != None else '' + 'T' if symmetricalGLCM else 'F', tmp_dict)
                                        
                                        results.update(glcm)
                                        
                        except IndexError as err:
                            print(f"GLCM: {err}")

                    if self.FEATURES['GLZSM']:
                        try:
                            glzsm: dict[str, float] = self._gray_level_size_zone_matrix(prefix)
                            results.update(glzsm)
                        except IndexError as err:
                            print(f"GLZSM: {err}")

                    if self.FEATURES['GLRLM']:
                        try:
                            for weightingNorm in self._glcm_weights:
                                glrlm: dict[str, float] = self._run_length_matrix(prefix + weightingNorm if weightingNorm != None else '', weightingNorm)
                                results.update(glrlm)
                        except IndexError as err:
                            print(f"GLRLM: {err}")

                    if self.FEATURES['NGTDM']:
                        try:
                            for distances in range(self._distance_min,self._distance_max):
                                ngtdm: dict[str, float] = self._neighbouring_gray_tone_difference_matrix(prefix + str(distances), [distances])
                                results.update(ngtdm)
                        except IndexError as err:
                            print(f"NGTDM: {err}")

                    if self.FEATURES['GLDM']:
                        try:
                            gldm: dict[str, float] = self._gray_level_dependence_matrix(prefix)
                            results.update(gldm)
                        except IndexError as err:
                            print(f"GLDM: {err}")

            if self._file is not None:
                if self._header:
                    self._make_header(results)
                    self._header = False
                self._file.write('%s,' % (image_name))
                self._write_features(results)

            return results

        except OSError as err:
            print(f"OS error: {err}")
            
        except ValueError as err:
            print(f"Could not convert data to an integer {err=}")
            
        except Exception as err:
            print(f"Unexpected {err=}, {type(err)=}")


    def _make_header(self, features: dict[str, float]) -> None:
        """Write the header row to the output file based on the keys of the features dictionary.

        Args:
            features (dict[str, float]): A dictionary containing the computed features, where keys are feature names and values are feature values.
        """
        if self._header and self._file is not None:
            for key, _ in features.items():
                self._file.write(f"{key},")
            self._file.write('\n')


    def _write_features(self, features: dict[str, float]) -> None:
        """Write the feature values to the output file in the same order as the header.

        Args:
            features (dict[str, float]): A dictionary containing the computed features, where keys are feature names and values are feature values.
        """
        if self._file is not None:
            for _, val in features.items():
                self._file.write(f"{val:0.10f},")
            self._file.write('\n')


    def _gradient_map_features(self, prefix: str = '') -> dict[str, float]:
        """Compute gradient-based features from the region of interest (ROI) using a simple finite difference method to estimate the gradient magnitude and then calculate statistical features from the gradient values.

        Args:
            prefix (str, optional): The prefix for the feature names. Defaults to ''.

        Returns:
            dict[str, float]: A dictionary containing the computed gradient-based features.
        """
        prefix = prefix + 'GRAD'
        grad: dict[str, float] = {}
        empty: np.ndarray = np.zeros(self._roi.shape[:2], dtype=np.uint8)
        
        h, w = self._roi.shape[:2]
        inc_y: np.ndarray = empty.copy()
        inc_y[1:h, :] = self._roi[:h-1, :]
        inc_x: np.ndarray = empty.copy()
        inc_x[:,1:w] = self._roi[:,:w-1]
        dec_x: np.ndarray = empty.copy()
        dec_x[:,:w-1] = self._roi[:,1:w]
        dec_y: np.ndarray = empty
        dec_y[:h-1, :] = self._roi[1:h, :]

        g: np.ndarray = np.sqrt((inc_x - dec_x)**2 + (inc_y - dec_y)**2)
        g = g[1:h-1, 1:w-1]

        if self._mask is not None:
            self._mask = self._mask[1:h-1, 1:w-1]
            values: np.ndarray = g[np.where(self._mask == 1)]
        else:
            values: np.ndarray = g.flatten()

        area: float  = 1 / len(values)
        mean_value: float = float(np.mean(values))
        grad[prefix + 'Mean'] = float(mean_value * area)
        grad[prefix + 'Variance'] = float((np.mean(np.abs(values - mean_value)**2)) * area)
        grad[prefix + 'Skewness'] = float(scipy.stats.skew(values) * area)
        grad[prefix + 'Kurtosis'] = float(scipy.stats.kurtosis(values) * area)
        grad[prefix + 'NonZeros'] = len(np.where(values>0))
        return grad


    def _first_order_features(self, prefix: str = '') -> dict[str, float]:
        """Compute first-order statistical features from the region of interest (ROI) using the PyRadiomics library.

        Args:
            prefix (str, optional): The prefix for the feature names. Defaults to ''.

        Returns:
            dict[str, float]: A dictionary containing the computed first-order features.
        """
        prefix = prefix + 'FOF'
        featuresFOF = radiomics.firstorder.RadiomicsFirstOrder(self._roi, self._mask) # type: ignore
        featuresFOF.enableAllFeatures()
        featuresFOF._initCalculation()

        fof: dict[str, float] = {}
        fof[prefix + '10Percentile'] = featuresFOF.get10PercentileFeatureValue()[0]
        fof[prefix + '90Percentile'] = featuresFOF.get90PercentileFeatureValue()[0]
        fof[prefix + 'Energy'] = featuresFOF.getEnergyFeatureValue()[0]
        fof[prefix + 'Entropy'] = featuresFOF.getEntropyFeatureValue()[0]
        fof[prefix + 'InterquartileRange'] = featuresFOF.getInterquartileRangeFeatureValue()[0]
        fof[prefix + 'Kurtosis'] = featuresFOF.getKurtosisFeatureValue()[0]
        fof[prefix + 'MeanAbsoluteDeviation'] = featuresFOF.getMeanAbsoluteDeviationFeatureValue()[0]
        fof[prefix + 'Mean'] = featuresFOF.getMeanFeatureValue()[0]
        fof[prefix + 'Max'] = featuresFOF.getMaximumFeatureValue()[0]
        fof[prefix + 'Median'] = featuresFOF.getMedianFeatureValue()[0]
        fof[prefix + 'Min'] = featuresFOF.getMinimumFeatureValue()[0]
        fof[prefix + 'Range'] = featuresFOF.getRangeFeatureValue()[0]
        fof[prefix + 'RobustMeanAbsoluteDeviation'] = featuresFOF.getRobustMeanAbsoluteDeviationFeatureValue()[0]
        fof[prefix + 'RMS'] = featuresFOF.getRootMeanSquaredFeatureValue()[0]
        fof[prefix + 'Skewness'] = featuresFOF.getSkewnessFeatureValue()[0]
        fof[prefix + 'STD'] = featuresFOF.getStandardDeviationFeatureValue()[0]
        fof[prefix + 'TotalEnergy'] = featuresFOF.getTotalEnergyFeatureValue()[0]
        fof[prefix + 'Uniformity'] = featuresFOF.getUniformityFeatureValue()[0]
        fof[prefix + 'Variance'] = featuresFOF.getVarianceFeatureValue()[0]

        return fof


    def _gray_level_cooccurrence_matrix(self, prefix: str = '', args: dict[str, str | int | None] = {}) -> dict[str, float]:
        """Compute gray level co-occurrence matrix (GLCM) features from the region of interest (ROI) using the PyRadiomics library.

        Args:
            prefix (str, optional): The prefix for the feature names. Defaults to ''.
            args (dict[str, str  |  int  |  None], optional): The arguments for the GLCM computation. Defaults to {}.

        Returns:
            dict[str, float]: A dictionary containing the computed GLCM features.
        """
        prefix = prefix + 'GLCM'
        featuresGLCM = radiomics.glcm.RadiomicsGLCM(self._roi, self._mask, distances=[args['distances']],  # type: ignore
                                                    weightingNorm=args['weightingNorm'], symmetricalGLCM=args['symmetricalGLCM'])
        featuresGLCM.enableAllFeatures()
        featuresGLCM._initCalculation()

        glcm: dict[str, float] = {}
        glcm[prefix + 'Autocorrelation'] = featuresGLCM.getAutocorrelationFeatureValue()[0]
        glcm[prefix + 'JointAvg'] = featuresGLCM.getJointAverageFeatureValue()[0]
        glcm[prefix + 'ClusterProminence'] = featuresGLCM.getClusterProminenceFeatureValue()[0]
        glcm[prefix + 'ClusterShade'] = featuresGLCM.getClusterShadeFeatureValue()[0]
        glcm[prefix + 'ClusterTendency'] = featuresGLCM.getClusterTendencyFeatureValue()[0]
        glcm[prefix + 'Contrast'] = featuresGLCM.getContrastFeatureValue()[0]
        glcm[prefix + 'Correlation'] = featuresGLCM.getCorrelationFeatureValue()[0]
        glcm[prefix + 'DiffAvg'] = featuresGLCM.getDifferenceAverageFeatureValue()[0]
        glcm[prefix + 'DiffEntropy'] = featuresGLCM.getDifferenceEntropyFeatureValue()[0]
        glcm[prefix + 'DiffVar'] = featuresGLCM.getDifferenceVarianceFeatureValue()[0]
        # glcm[prefix + 'Dissimilarity'] = featuresGLCM.getDissimilarityFeatureValue()
        glcm[prefix + 'JointEnergy'] = featuresGLCM.getJointEnergyFeatureValue()[0]
        glcm[prefix + 'JointEntropy'] = featuresGLCM.getJointEntropyFeatureValue()[0]
        # glcm[prefix + 'Homogeneity1'] = featuresGLCM.getHomogeneity1FeatureValue()
        # glcm[prefix + 'Homogeneity2'] = featuresGLCM.getHomogeneity2FeatureValue()
        glcm[prefix + 'Imc1'] = featuresGLCM.getImc1FeatureValue()[0]
        glcm[prefix + 'Imc2'] = featuresGLCM.getImc2FeatureValue()[0]
        glcm[prefix + 'Idm'] = featuresGLCM.getIdmFeatureValue()[0]
        mcc = featuresGLCM.getMCCFeatureValue()
        if isinstance(mcc, int):
            glcm[prefix + 'MCC'] = featuresGLCM.getMCCFeatureValue()
        else:
            glcm[prefix + 'MCC'] = featuresGLCM.getMCCFeatureValue()[0]
        glcm[prefix + 'Idmn'] = featuresGLCM.getIdmnFeatureValue()[0]
        glcm[prefix + 'ID'] = featuresGLCM.getIdFeatureValue()[0]
        glcm[prefix + 'Idn'] = featuresGLCM.getIdnFeatureValue()[0]
        glcm[prefix + 'InverseVariance'] = featuresGLCM.getInverseVarianceFeatureValue()[0]
        glcm[prefix + 'MaxProbability'] = featuresGLCM.getMaximumProbabilityFeatureValue()[0]
        # glcm[prefix + 'SumAverage'] = featuresGLCM.getSumAverageFeatureValue()
        # glcm[prefix + 'SumVariance'] = featuresGLCM.getSumVarianceFeatureValue()
        glcm[prefix + 'SumEntropy'] = featuresGLCM.getSumEntropyFeatureValue()[0]
        glcm[prefix + 'SumSquares'] = featuresGLCM.getSumSquaresFeatureValue()[0]

        return glcm


    def _gray_level_size_zone_matrix(self, prefix: str = '') -> dict[str, float]:
        """Compute gray level size zone matrix (GLSZM) features from the region of interest (ROI) using the PyRadiomics library.

        Args:
            prefix (str, optional): The prefix for the feature names. Defaults to ''.

        Returns:
            dict[str, float]: A dictionary containing the computed GLSZM features.
        """
        prefix = prefix + 'GLSZM'
        featuresGLSZM = radiomics.glszm.RadiomicsGLSZM(self._roi, self._mask) # type: ignore
        featuresGLSZM.enableAllFeatures()
        featuresGLSZM._initCalculation()

        glszm: dict[str, float] = {}
        glszm[prefix + 'SmallAreaEmph'] = featuresGLSZM.getSmallAreaEmphasisFeatureValue()[0]
        glszm[prefix + 'LargeAreaEmph'] = featuresGLSZM.getLargeAreaEmphasisFeatureValue()[0]
        glszm[prefix + 'GrayLevelNonUniformity'] = featuresGLSZM.getGrayLevelNonUniformityFeatureValue()[0]
        glszm[prefix + 'SizeZoneNonUniformity'] = featuresGLSZM.getSizeZoneNonUniformityFeatureValue()[0]
        glszm[prefix + 'ZonePercentage'] = featuresGLSZM.getZonePercentageFeatureValue()[0]
        glszm[prefix + 'GrayLevelVar'] = featuresGLSZM.getGrayLevelVarianceFeatureValue()[0]
        glszm[prefix + 'ZoneVar'] = featuresGLSZM.getZoneVarianceFeatureValue()[0]
        glszm[prefix + 'ZoneEntropy'] = featuresGLSZM.getZoneEntropyFeatureValue()[0]
        glszm[prefix + 'LowGrayLevelZoneEmph'] = featuresGLSZM.getLowGrayLevelZoneEmphasisFeatureValue()[0]
        glszm[prefix + 'HighGrayLevelZoneEmph'] = featuresGLSZM.getHighGrayLevelZoneEmphasisFeatureValue()[0]
        glszm[prefix + 'SmallAreaLowGrayLevelEmph'] = featuresGLSZM.getSmallAreaLowGrayLevelEmphasisFeatureValue()[0]
        glszm[prefix + 'SmallAreaHighGrayLevelEmph'] = featuresGLSZM.getSmallAreaHighGrayLevelEmphasisFeatureValue()[0]
        glszm[prefix + 'LargeAreaLowGrayLevelEmph'] = featuresGLSZM.getLargeAreaLowGrayLevelEmphasisFeatureValue()[0]
        glszm[prefix + 'LargeAreaHighGrayLevelEmph'] = featuresGLSZM.getLargeAreaHighGrayLevelEmphasisFeatureValue()[0]

        return glszm


    def _run_length_matrix(self, prefix: str = '', weightingNorm: str | None = '') -> dict[str, float]:
        """Compute gray level run length matrix (GLRLM) features from the region of interest (ROI) using the PyRadiomics library, with support for different weighting norms for direction aggregation.

        Args:
            prefix (str, optional): The prefix for the feature names. Defaults to ''.
            weightingNorm (str | None, optional): The weighting norm for direction aggregation. Defaults to ''.

        Returns:
            dict[str, float]: A dictionary containing the computed GLRLM features.
        """
        prefix = prefix + 'GLRLM' 
        featuresGLRLM = radiomics.glrlm.RadiomicsGLRLM(self._roi, self._mask, weightingNorm=weightingNorm) # type: ignore
        featuresGLRLM.enableAllFeatures()
        featuresGLRLM._initCalculation()

        glrlm: dict[str, float] = {}
        glrlm[prefix + 'ShortRunEmphasis'] = featuresGLRLM.getShortRunEmphasisFeatureValue()[0]
        glrlm[prefix + 'LongRunEmphasis'] = featuresGLRLM.getLongRunEmphasisFeatureValue()[0]
        glrlm[prefix + 'GrayLevelNonUniformity'] = featuresGLRLM.getGrayLevelNonUniformityFeatureValue()[0]
        glrlm[prefix + 'GrayLevelNonUniformityNormalized'] = featuresGLRLM.getGrayLevelNonUniformityNormalizedFeatureValue()[0]
        glrlm[prefix + 'RunLengthNonUniformity'] = featuresGLRLM.getRunLengthNonUniformityFeatureValue()[0]
        glrlm[prefix + 'RunLengthNonUniformityNormalized'] = featuresGLRLM.getRunLengthNonUniformityNormalizedFeatureValue()[0]
        glrlm[prefix + 'RunPercentage'] = featuresGLRLM.getRunPercentageFeatureValue()[0]
        glrlm[prefix + 'GrayLevelVariance'] = featuresGLRLM.getGrayLevelVarianceFeatureValue()[0]
        glrlm[prefix + 'RunVariance'] = featuresGLRLM.getRunVarianceFeatureValue()[0]
        glrlm[prefix + 'RunEntropy'] = featuresGLRLM.getRunEntropyFeatureValue()[0]
        glrlm[prefix + 'LowGrayLevelRunEmphasis'] = featuresGLRLM.getLowGrayLevelRunEmphasisFeatureValue()[0]
        glrlm[prefix + 'HighGrayLevelRunEmphasis'] = featuresGLRLM.getHighGrayLevelRunEmphasisFeatureValue()[0]
        glrlm[prefix + 'ShortRunLowGrayLevelEmphasis'] = featuresGLRLM.getShortRunLowGrayLevelEmphasisFeatureValue()[0]
        glrlm[prefix + 'ShortRunHighGrayLevelEmphasis'] = featuresGLRLM.getShortRunHighGrayLevelEmphasisFeatureValue()[0]
        glrlm[prefix + 'LongRunLowGrayLevelEmphasis'] = featuresGLRLM.getLongRunLowGrayLevelEmphasisFeatureValue()[0]
        glrlm[prefix + 'LongRunHighGrayLevelEmphasis'] = featuresGLRLM.getLongRunHighGrayLevelEmphasisFeatureValue()[0]

        return glrlm


    def _neighbouring_gray_tone_difference_matrix(self, prefix: str = '', distances: list[int] = []) -> dict[str, float]:
        """Compute neighboring gray tone difference matrix (NGTDM) features from the region of interest (ROI) using the PyRadiomics library, with support for different distances for neighborhood definition.

        Args:
            prefix (str, optional): The prefix for the feature names. Defaults to ''.
            distances (list[int], optional): The distances for neighborhood definition. Defaults to [].

        Returns:
            dict[str, float]: A dictionary containing the computed NGTDM features.
        """
        prefix = prefix + 'NGTDM'
        featuresNGTDM = radiomics.ngtdm.RadiomicsNGTDM(self._roi, self._mask, distances=distances) # type: ignore
        featuresNGTDM.enableAllFeatures()
        featuresNGTDM._initCalculation()

        ngtdm: dict[str, float] = {}
        ngtdm[prefix + 'Coarseness'] = featuresNGTDM.getCoarsenessFeatureValue()[0]
        ngtdm[prefix + 'Contrast'] = featuresNGTDM.getContrastFeatureValue()[0]
        ngtdm[prefix + 'Busyness'] = featuresNGTDM.getBusynessFeatureValue()[0]
        ngtdm[prefix + 'Complexity'] = featuresNGTDM.getComplexityFeatureValue()[0]
        ngtdm[prefix + 'Strength'] = featuresNGTDM.getStrengthFeatureValue()[0]

        return ngtdm


    def _gray_level_dependence_matrix(self, prefix: str='') -> dict[str, float]:
        """Compute gray level dependence matrix (GLDM) features from the region of interest (ROI) using the PyRadiomics library.

        Args:
            prefix (str, optional): The prefix for the feature names. Defaults to ''.

        Returns:
            dict[str, float]: A dictionary containing the computed GLDM features.
        """
        prefix = prefix + 'GLDM'
        featuresGLDM = radiomics.gldm.RadiomicsGLDM(self._roi, self._mask) # type: ignore
        featuresGLDM.enableAllFeatures()
        featuresGLDM._initCalculation()

        gldm: dict[str, float] = {}
        gldm[prefix + 'SmallDependenceEmph'] = featuresGLDM.getSmallDependenceEmphasisFeatureValue()[0]
        gldm[prefix + 'LargeDependendeEmph'] = featuresGLDM.getLargeDependenceEmphasisFeatureValue()[0]
        gldm[prefix + 'GrayLevelNonUniformity'] = featuresGLDM.getGrayLevelNonUniformityFeatureValue()[0]
        gldm[prefix + 'DependenceNonUniformity'] = featuresGLDM.getDependenceNonUniformityFeatureValue()[0]
        gldm[prefix + 'DependenceNonUniformityNormalized'] = featuresGLDM.getDependenceNonUniformityNormalizedFeatureValue()[0]
        gldm[prefix + 'GrayLevelVariance'] = featuresGLDM.getGrayLevelVarianceFeatureValue()[0]
        gldm[prefix + 'DependenceVariance'] = featuresGLDM.getDependenceVarianceFeatureValue()[0]
        gldm[prefix + 'DependenceEntropy'] = featuresGLDM.getDependenceEntropyFeatureValue()[0]
        # gldm[prefix + 'DependencePercentage'] = featuresGLDM.getDependencePercentageFeatureValue()
        gldm[prefix + 'LowGrayLevelEmph'] = featuresGLDM.getLowGrayLevelEmphasisFeatureValue()[0]
        gldm[prefix + 'HighGrayLevelEmph'] = featuresGLDM.getHighGrayLevelEmphasisFeatureValue()[0]
        gldm[prefix + 'SmallDependenceLowGrayLevelEmph'] = featuresGLDM.getSmallDependenceLowGrayLevelEmphasisFeatureValue()[0]
        gldm[prefix + 'SmallDependenceHighGrayLevelEmph'] = featuresGLDM.getSmallDependenceHighGrayLevelEmphasisFeatureValue()[0]
        gldm[prefix + 'LargeDependenceLowGrayLevelEmph'] = featuresGLDM.getLargeDependenceLowGrayLevelEmphasisFeatureValue()[0]
        gldm[prefix + 'LargeDependenceHighGrayLevelEmph'] = featuresGLDM.getLargeDependenceHighGrayLevelEmphasisFeatureValue()[0]

        return gldm