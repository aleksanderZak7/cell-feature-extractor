import os
import argparse
from pathlib import Path


class ArgumentHandler:
    """Handles CLI arguments for cell-feature-extractor."""

    __slots__ = ("_parser", "_args")

    def __init__(self) -> None:
        self._parser = argparse.ArgumentParser(
            prog="python -m cellfex",
            description=("Cell feature extraction from histopathological images using StarDist.\nComputes shape and/or texture (radiomic) features for each detected cancer cell."),
            formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        )
        self._define_arguments()
        self._args = vars(self._parser.parse_args())
        self._validate()
        
    
    def __repr__(self) -> str:
        """Return a formatted string representation of the Argument Handler and its current configuration."""
        lines = ["ArgumentHandler config:"]
        for key, val in self._args.items():
            lines.append(f"\t{key:<20} = {val}")
        return '\n'.join(lines)
    

    def _define_arguments(self) -> None:
        """Define CLI arguments and groups."""
        # -- Paths --
        paths = self._parser.add_argument_group("Paths")
        paths.add_argument("-i", "--input", type=Path, required=True, help="Folder with input image tiles.")
        paths.add_argument("-m", "--masks", type=Path, required=True, help="Folder with cancer region masks (same filenames as input).")
        paths.add_argument("-o", "--output", type=Path, required=True, help="Output file path (extension determines format: .csv or .parquet).")
        paths.add_argument("--output-pkl", type=Path, default=None, metavar="DIR", help="Optional folder to save StarDist detail PKL files (coord, prob).")

        # -- Input/Output format --
        fmt = self._parser.add_argument_group("Input/Output format")
        fmt.add_argument("--input-format", choices=["png", "jpg", "jpeg", "tif", "tiff", "bmp"], default="png", metavar="EXT", help="Input image file format (extension).")
        fmt.add_argument("--save-gap", type=int, default=16, metavar='N', help="Flush results to disk every N processed images.")

        # -- Parallelism --
        perf = self._parser.add_argument_group("Performance")
        perf.add_argument("--workers", type=int, default=None, metavar='N', help="Number of ProcessPoolExecutor workers. Defaults to max(2, CPU_count - 2). Respects SLURM_CPUS_PER_TASK if set.")

        # -- StarDist --
        sd = self._parser.add_argument_group("StarDist")
        sd.add_argument("--prob-thresh", type=float, default=0.34, metavar="FLOAT", help="StarDist probability threshold for instance detection.")
        sd.add_argument("--nms-thresh", type=float, default=0.30, metavar="FLOAT", help="StarDist non-maximum suppression threshold.")

        # -- Feature selection --
        feat = self._parser.add_argument_group("Feature selection")
        feat.add_argument("--no-shape", action="store_true", help="Skip shape feature computation.")
        feat.add_argument("--no-texture", action="store_true", help="Skip texture (radiomic) feature computation.")
        feat.add_argument("--features", nargs='+', choices=["FOF", "GLCM", "GLZSM", "GLRLM", "NGTDM", "GLDM", "GRAD"], default=["FOF", "GLCM", "GLZSM", "GLRLM", "NGTDM", "GLDM", "GRAD"],
            metavar="FEATURE", help="Texture feature groups to compute. Choices: FOF GLCM GLZSM GLRLM NGTDM GLDM GRAD.")

        # -- Quantisation & normalisation --
        quant = self._parser.add_argument_group("Quantisation & normalisation")
        quant.add_argument("--norms", nargs='+', choices=["D", "S", "M", "N"], default=["D", "S", "M", "N"],
            metavar="NORM", help="Intensity normalisation types applied before texture extraction. D=none, S=mean±3std, M=min-max, N=percentile.")
        quant.add_argument("--bits", nargs='+', type=int, choices=[1, 2, 3, 4, 5, 6, 7, 8], default=[8], metavar="BITS", help="Quantisation bit depth(s) for texture features.")
        quant.add_argument("--distances", nargs='+', type=int, default=[1], metavar='D', help="GLCM co-occurrence distances.")
        quant.add_argument("--glcm-weights", nargs='+', choices=["manhattan", "euclidean", "infinity", "no_weighting", "none"], 
            default=["manhattan", "euclidean", "infinity", "no_weighting", "none"], metavar='W', help=("GLCM weighting norms for direction aggregation. "
            "Choices: manhattan euclidean infinity no_weighting none. Default: all five."))
        
    
    def _validate(self) -> None:
        """Cross-argument validation — called after parsing."""
        if not self._args["input"].is_dir():
            self._parser.error(f"Input path is not a directory: {self._args['input']}")
            
        if self._args["no_shape"] and self._args["no_texture"]:
            self._parser.error("--no-shape and --no-texture cannot both be set: there would be nothing to compute.")


    @property
    def input(self) -> Path:
        """Input directory containing image tiles."""
        return self._args["input"]

    @property
    def masks(self) -> Path:
        """Input directory containing cancer region masks."""
        return self._args["masks"]

    @property
    def output(self) -> Path:
        """Output file path for extracted features (extension determines format: .csv or .parquet)."""
        return self._args["output"]

    @property
    def output_pkl(self) -> Path | None:
        """Optional output directory for StarDist detail PKL files (coord, prob)."""
        return self._args["output_pkl"]

    @property
    def output_format(self) -> str:
        """Determine output format based on the output file extension."""
        suffix = self._args["output"].suffix.lower()
        if suffix == ".parquet":
            return "parquet"
        if suffix == ".csv":
            return "csv"
        raise ValueError(f"Unsupported output file format: {suffix}. Use .csv or .parquet!")
    
    @property
    def input_format(self) -> str:
        """Input image file format (extension)."""
        return self._args["input_format"]

    @property
    def save_gap(self) -> int:
        """Number of processed images after which results are flushed to disk."""
        return self._args["save_gap"]

    @property
    def workers(self) -> int:
        """Number of ProcessPoolExecutor workers. Defaults to max(2, CPU_count - 2). Respects SLURM_CPUS_PER_TASK if set."""
        if self._args["workers"] is not None:
            return self._args["workers"]
        slurm = int(os.environ.get("SLURM_CPUS_PER_TASK", "0"))
        cpus = slurm or (os.cpu_count() or 4)
        return max(2, cpus - 2)

    @property
    def prob_thresh(self) -> float:
        """StarDist probability threshold for instance detection."""
        return self._args["prob_thresh"]

    @property
    def nms_thresh(self) -> float:
        """Non-Maximum Suppression threshold for instance detection."""
        return self._args["nms_thresh"]

    @property
    def compute_shape(self) -> bool:
        """Determine if shape features should be computed."""
        return not self._args["no_shape"]

    @property
    def compute_texture(self) -> bool:
        """Determine if texture features should be computed."""
        return not self._args["no_texture"]

    @property
    def features(self) -> list[str]:
        """Return the list of features to compute."""
        return self._args["features"]

    @property
    def norms(self) -> list[str]:
        """Return the list of normalization methods."""
        return self._args["norms"]

    @property
    def bits(self) -> list[int]:
        """Return the list of bit depths."""
        return self._args["bits"]

    @property
    def distances(self) -> list[int]:
        """Return the list of GLCM co-occurrence distances."""
        return self._args["distances"]

    @property
    def glcm_weights(self) -> list[str | None]:
        """Return the list of GLCM weighting norms, converting 'none' to None."""
        return [None if w == "none" else w for w in self._args["glcm_weights"]]