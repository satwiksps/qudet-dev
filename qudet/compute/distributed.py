"""
Distributed quantum circuit encoding using Dask.

Splits large datasets into partitions and encodes them in parallel across
CPU workers before batch submission to a quantum backend.
"""

import logging
from typing import List, Union

import numpy as np
import pandas as pd

from qudet.core.base import BaseEncoder

logger = logging.getLogger(__name__)

try:
    import dask.dataframe as dd
    from dask.distributed import Client, LocalCluster
except ImportError:
    HAS_DASK = False
else:
    HAS_DASK = True


def _encode_partition(frame: pd.DataFrame, encoder: BaseEncoder) -> pd.Series:
    """Send only the encoder to workers, keeping the client and cluster local."""
    return pd.Series(
        [encoder.encode(row) for row in frame.to_numpy()],
        index=frame.index,
        dtype=object,
        name="circuits",
    )


class DistributedQuantumProcessor:
    """Manage parallel quantum encoding of large datasets using Dask.

    Splits massive datasets into chunks, encodes them on parallel CPU workers,
    and prepares them for batch submission to the QPU. Falls back to serial
    processing when Dask is not available.

    Example:
        >>> processor = DistributedQuantumProcessor(
        ...     encoder=StatevectorEncoder(4), n_workers=4
        ... )
        >>> circuits = processor.process_large_dataset(large_df)
        >>> processor.shutdown()
    """

    def __init__(self, encoder: BaseEncoder, n_workers: int = 4) -> None:
        """Initialize the distributed quantum processor.

        Args:
            encoder: Quantum encoder to apply to each data row.
            n_workers: Number of parallel Dask worker processes.
        """
        if not isinstance(n_workers, int) or n_workers < 1:
            raise ValueError("n_workers must be a positive integer")
        self.encoder = encoder
        self.n_workers = n_workers
        self.client = None
        self.cluster = None

        if HAS_DASK:
            self.cluster = LocalCluster(n_workers=n_workers, silence_logs=False)
            self.client = Client(self.cluster)
            logger.info("Dask cluster started: %s", self.client.dashboard_link)
        else:
            logger.warning("Dask not installed. Running in serial mode.")

    def process_large_dataset(self, data: Union[np.ndarray, pd.DataFrame, "dd.DataFrame"]) -> List:
        """Encode a large dataset in parallel across the Dask cluster.

        Args:
            data: Input data to encode. Rows are treated as individual samples.
                Accepts a 2-D NumPy array, pandas DataFrame or Dask DataFrame.

        Returns:
            List of encoded quantum circuits (one per row).
        """
        if isinstance(data, np.ndarray):
            if data.ndim != 2:
                raise ValueError("data must be 2-D")
            data = pd.DataFrame(data)

        if not HAS_DASK:
            logger.info("Dask unavailable — encoding serially")
            return _encode_partition(data, self.encoder).tolist()

        if isinstance(data, pd.DataFrame):
            # Sorting by index here would silently reorder samples relative to labels.
            data = dd.from_pandas(data, npartitions=self.n_workers, sort=False)

        results = data.map_partitions(
            _encode_partition, self.encoder, meta=("circuits", "object")
        ).compute(scheduler=self.client)
        logger.info("Distributed encoding complete: %d circuits", len(results))
        return results.tolist()

    def shutdown(self) -> None:
        """Gracefully shut down the Dask cluster.

        Should be called when processing is complete to free resources.
        """
        if self.client:
            self.client.close()
            self.cluster.close()
            logger.info("Dask cluster shut down")
