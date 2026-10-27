import os
import time
os.environ["MKL_NUM_THREADS"] = '1'
os.environ["OMP_NUM_THREADS"] = '1'
os.environ["OPENBLAS_NUM_THREADS"] = '1'
os.environ["TF_CPP_MIN_LOG_LEVEL"] = '2'

from cellfex.core.pipeline import Pipeline
from cellfex.io.result_exporter import ResultExporter
from cellfex.cli.argument_handler import ArgumentHandler


def main() -> None:
    args = ArgumentHandler()
    feat_cfg: dict[str, list] = {
        "features": args.features,
        "norms": args.norms,
        "bits": args.bits,
        "distances": args.distances,
        "glcm_weights": args.glcm_weights}
    
    exporter = ResultExporter(args.output, fmt=args.output_format)
    pipeline = Pipeline(args.input, args.masks, args.input_format, exporter, args.output_pkl, args.workers, 
                        args.prob_thresh, args.nms_thresh, args.compute_shape, args.compute_texture, feat_cfg, args.save_gap)
    
    start: float = time.perf_counter()
    pipeline.run()
    elapsed: float = time.perf_counter() - start
    
    hours, rem = divmod(int(elapsed), 3600)
    mins, secs = divmod(rem, 60)
    print(f"\nProcessing completed. Time: {hours:02d}:{mins:02d}:{secs:02d}")


if __name__ == "__main__":
    main()


""" 
usage: python -m cellfex [-h] -i INPUT -m MASKS -o OUTPUT [--output-pkl DIR] [--input-format EXT] [--save-gap N] [--workers N] 
                         [--prob-thresh FLOAT] [--nms-thresh FLOAT] [--no-shape] [--no-texture] [--features FEATURE [FEATURE ...]] 
                         [--norms NORM [NORM ...]] [--bits BITS [BITS ...]] [--distances D [D ...]] [--glcm-weights W [W ...]]

Cell feature extraction from histopathological images using StarDist. Computes shape and/or texture (radiomic) features for each detected cancer cell.

options:
  -h, --help            Show this help message and exit

Paths:
  -i INPUT, --input INPUT
                        Folder with input image tiles. (default: None)
  -m MASKS, --masks MASKS
                        Folder with cancer region masks (same filenames as input). (default: None)
  -o OUTPUT, --output OUTPUT
                        Output file path (extension determines format: .csv or .parquet). (default: None)
  --output-pkl DIR      Optional folder to save StarDist detail PKL files (coord, prob). (default: None)

Input/Output format:
  --input-format EXT    Input image file format (extension). (default: png)
  --save-gap N          Flush results to disk every N processed images. (default: 16)

Performance:
  --workers N           Number of ProcessPoolExecutor workers. Defaults to max(2, CPU_count - 2). Respects SLURM_CPUS_PER_TASK if set. 
                        (default: None)

StarDist:
  --prob-thresh FLOAT   StarDist probability threshold for instance detection. (default: 0.34)
  --nms-thresh FLOAT    StarDist non-maximum suppression threshold. (default: 0.3)

Feature selection:
  --no-shape            Skip shape feature computation. (default: False)
  --no-texture          Skip texture (radiomic) feature computation. (default: False)
  --features FEATURE [FEATURE ...]
                        Texture feature groups to compute. Choices: FOF GLCM GLZSM GLRLM NGTDM GLDM GRAD. 
                        (default: ['FOF', 'GLCM', 'GLZSM', 'GLRLM', 'NGTDM', 'GLDM', 'GRAD'])

Quantisation & normalisation:
  --norms NORM [NORM ...]
                        Intensity normalisation types applied before texture extraction. D=none, S=mean±3std, M=min-max, N=percentile. 
                        (default: ['D', 'S', 'M', 'N'])
  --bits BITS [BITS ...]
                        Quantisation bit depth(s) for texture features. (default: [8])
  --distances D [D ...]
                        GLCM co-occurrence distances. (default: [1])
  --glcm-weights W [W ...]
                        GLCM weighting norms for direction aggregation. Choices: manhattan euclidean infinity no_weighting none. Default: all five. 
                        (default: ['manhattan', 'euclidean', 'infinity', 'no_weighting', 'none'])
"""