import pandas as pd
from pathlib import Path


class ResultExporter:
    """Handles exporting results to CSV or Parquet. For Parquet, it writes intermediate chunk files and merges them on close to avoid memory issues."""
    
    __slots__ = ("_path", "_fmt", "_chunk_idx", "_first_write")


    def __init__(self, output_file_path: Path, fmt: str = "csv") -> None:
        """Initialize the exporter.

        Args:
            output_file_path (Path): Output file path (extension determines format: .csv or .parquet).
            fmt (str, optional): Format to use for exporting. Defaults to "csv".

        Raises:
            ValueError: If an unsupported format is provided.
        """
        if fmt not in ("csv", "parquet"):
            raise ValueError(f"Unsupported format: {fmt!r}. Use 'csv' or 'parquet'.")

        self._path: Path = output_file_path
        output_file_path.parent.mkdir(parents=True, exist_ok=True)
        
        self._fmt: str = fmt
        self._chunk_idx: int = 0
        self._first_write: bool = not self._path.exists()


    def flush(self, rows: list[dict]) -> None:
        """Flush a batch of rows to the output file. For CSV, it appends directly. For Parquet, it writes to intermediate chunk files.

        Args:
            rows (list[dict]): List of result rows to export.
        """
        if not rows:
            return
        
        if self._fmt == "csv":
            self._flush_csv(rows)
            
        else:
            self._flush_parquet_chunk(rows)


    def close(self) -> None:
        """Finalize the export. For Parquet, it merges all chunk files into the final output file and deletes the chunks."""
        if self._fmt == "parquet":
            self._merge_parquet_chunks()


    def _flush_csv(self, rows: list[dict]) -> None:
        """Flush rows to a CSV file, appending if the file already exists. Writes the header only for the first write.

        Args:
            rows (list[dict]): List of result rows to export.
        """
        pd.DataFrame(rows).to_csv(self._path, mode='a', index=False, header=self._first_write)
        self._first_write = False


    def _flush_parquet_chunk(self, rows: list[dict]) -> None:
        """Flush rows to an intermediate Parquet chunk file. The final merge happens in the close() method.

        Args:
            rows (list[dict]): List of result rows to export.
        """
        chunk_path = self._path.parent / f"chunk_{self._chunk_idx:07d}.parquet"
        pd.DataFrame(rows).to_parquet(chunk_path, index=False, compression="snappy")
        self._chunk_idx += 1


    def _merge_parquet_chunks(self) -> None:
        """Merge all intermediate Parquet chunk files into the final output file and delete the chunks."""
        chunks: list[Path] = sorted(self._path.parent.glob("chunk_*.parquet"))
        if not chunks:
            return
        df: pd.DataFrame = pd.concat([pd.read_parquet(c) for c in chunks], ignore_index=True)
        df.to_parquet(self._path, index=False, compression="snappy")
        for chunk in chunks:
            chunk.unlink()