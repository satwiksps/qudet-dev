"""
Test suite for Quantum Parquet Loader (qudet.connectors.parquet)
"""

import numpy as np
import pandas as pd
import pytest

from qudet.connectors import parquet
from qudet.connectors.parquet import QuantumParquetLoader


class TestQuantumParquetLoader:
    """Test cases for QuantumParquetLoader class."""

    @pytest.fixture
    def sample_parquet_file(self, tmp_path):
        path = tmp_path / "samples.parquet"
        data = pd.DataFrame(
            np.arange(400).reshape(100, 4), columns=["feature1", "feature2", "feature3", "label"]
        )
        data.to_parquet(path, row_group_size=17)
        return str(path)

    def test_initialization(self, sample_parquet_file):
        """Test loader initialization."""

        loader = QuantumParquetLoader(sample_parquet_file, batch_size=25)

        assert loader.filepath == sample_parquet_file
        assert loader.batch_size == 25
        assert loader.encoder_type == "angle"

    def test_initialization_invalid_file(self):
        """Test error on invalid file path."""

        with pytest.raises(ValueError, match="Could not open"):
            QuantumParquetLoader("/nonexistent/file.parquet")

    def test_get_metadata(self, sample_parquet_file):
        """Test metadata retrieval."""

        loader = QuantumParquetLoader(sample_parquet_file)
        metadata = loader.get_metadata()

        assert "filepath" in metadata
        assert "num_rows" in metadata
        assert "num_columns" in metadata
        assert "num_row_groups" in metadata
        assert "column_names" in metadata

        assert metadata["num_rows"] == 100
        assert metadata["num_columns"] == 4

    def test_get_schema(self, sample_parquet_file):
        """Test schema retrieval."""

        loader = QuantumParquetLoader(sample_parquet_file)
        schema = loader.get_schema()

        assert "feature1" in schema
        assert "feature2" in schema
        assert "feature3" in schema
        assert "label" in schema

    def test_read_sample(self, sample_parquet_file):
        """Test reading sample rows."""

        loader = QuantumParquetLoader(sample_parquet_file)
        sample = loader.read_sample(n_rows=5)

        assert isinstance(sample, pd.DataFrame)
        assert len(sample) == 5
        assert list(sample.columns) == ["feature1", "feature2", "feature3", "label"]

    def test_iteration(self, sample_parquet_file):
        """Test iteration through batches."""

        loader = QuantumParquetLoader(sample_parquet_file, batch_size=25)

        total_rows = 0
        batch_count = 0

        for batch_data, batch_circuits in loader:
            # batch_data is numpy array from QuantumDataLoader
            assert isinstance(batch_data, np.ndarray)
            assert isinstance(batch_circuits, list)

            total_rows += len(batch_data)
            batch_count += 1

        assert total_rows == 100
        assert batch_count > 0

    def test_context_manager(self, sample_parquet_file):
        """Test context manager usage."""

        with QuantumParquetLoader(sample_parquet_file) as loader:
            assert loader is not None
            assert loader.filepath == sample_parquet_file

    @pytest.mark.parametrize("encoder", ["angle", "amplitude", "iqp"])
    def test_encoder_type_parameter(self, sample_parquet_file, encoder):
        with QuantumParquetLoader(
            sample_parquet_file, batch_size=6, encoder_type=encoder
        ) as loader:
            assert loader.encoder_type == encoder
            rows = []
            for data, circuits in loader:
                assert 0 < len(data) == len(circuits) <= 6
                rows.append(data)
            np.testing.assert_array_equal(np.vstack(rows), np.arange(400).reshape(100, 4))

    def test_sample_across_row_groups(self, sample_parquet_file):
        with QuantumParquetLoader(sample_parquet_file) as loader:
            np.testing.assert_array_equal(loader.read_sample(21), np.arange(84).reshape(21, 4))
            assert loader.read_sample(0).shape == (0, 4)
            assert len(loader.read_sample(200)) == 100

    def test_invalid_batch_size(self, sample_parquet_file):
        with pytest.raises(ValueError, match="batch_size"):
            QuantumParquetLoader(sample_parquet_file, batch_size=-1)


def test_initialization_without_parquet(monkeypatch):
    monkeypatch.setattr(parquet, "HAS_PARQUET", False)
    with pytest.raises(ImportError, match="PyArrow not installed"):
        QuantumParquetLoader("/some/file.parquet")
