"""
Connectors module for QuDET.

Provides data loading, streaming, transformation, serialization, and utility
classes for bridging classical data sources with quantum computing pipelines.

Submodules:
    loader: Core batch data loader with quantum encoding.
    sql: SQL database connector with chunked iteration.
    parquet: Apache Parquet file connector with row-group streaming.
    serialization: QASM / JSON / pickle persistence for circuits and models.
    streaming: Streaming buffers, iterators, validators, caches, and aggregators.
    transformation: Data transformations, metadata tracking, quality checks, profiling.
    utilities: Factory, batch processing, format conversion, splitting, sampling.
"""

from . import loader, parquet, serialization, sql, streaming, transformation, utilities
from .loader import QuantumDataLoader
from .parquet import QuantumParquetLoader
from .serialization import QuantumSerializer
from .sql import QuantumSQLLoader
from .streaming import (
    BatchAggregator,
    DataCacher,
    DataStreamIterator,
    DataValidator,
    StreamingDataBuffer,
)
from .transformation import DataMetadataTracker, DataProfiler, DataQualityChecker, DataTransformer
from .utilities import (
    DataBatchProcessor,
    DataConnectorFactory,
    DataFormatConverter,
    DataSampler,
    DataSplitter,
)

__all__ = [
    "loader",
    "sql",
    "parquet",
    "serialization",
    "streaming",
    "transformation",
    "utilities",
    "QuantumDataLoader",
    "QuantumSQLLoader",
    "QuantumParquetLoader",
    "QuantumSerializer",
    "StreamingDataBuffer",
    "DataStreamIterator",
    "DataValidator",
    "DataCacher",
    "BatchAggregator",
    "DataTransformer",
    "DataMetadataTracker",
    "DataQualityChecker",
    "DataProfiler",
    "DataConnectorFactory",
    "DataBatchProcessor",
    "DataFormatConverter",
    "DataSplitter",
    "DataSampler",
]
