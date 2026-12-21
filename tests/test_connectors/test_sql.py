"""Exercise SQL loaders against SQLite without a database service."""

import numpy as np
import pytest
from qiskit import QuantumCircuit

from qudet.connectors import sql
from qudet.connectors.sql import QuantumSQLLoader

DATABASE = "sqlite:///:memory:"
QUERY = "SELECT 1 AS a, 2 AS b UNION ALL SELECT 3, 4 UNION ALL SELECT 5, 6;"


def test_missing_dependency(monkeypatch):
    monkeypatch.setattr(sql, "HAS_SQL", False)
    with pytest.raises(ImportError, match="SQLAlchemy"):
        QuantumSQLLoader(DATABASE, QUERY)


@pytest.mark.parametrize("encoder", ["angle", "amplitude", "iqp"])
def test_sql_batches(encoder):
    with QuantumSQLLoader(DATABASE, QUERY, batch_size=2, encoder_type=encoder) as loader:
        assert loader.query == QUERY
        assert loader.batch_size == 2
        assert loader.encoder_type == encoder
        batches = list(loader)
        assert loader.get_batch_count() == len(batches) == 2
        assert [len(circuits) for _, circuits in batches] == [2, 1]
        assert all(isinstance(qc, QuantumCircuit) for _, circuits in batches for qc in circuits)
        rows = np.vstack([data for data, _ in batches])
        np.testing.assert_array_equal(rows, [[1, 2], [3, 4], [5, 6]])
        np.testing.assert_array_equal(loader.execute_query(limit=2), rows[:2])


def test_empty_query_has_no_batches():
    with QuantumSQLLoader(DATABASE, "SELECT 1 AS a WHERE 0") as loader:
        assert loader.encoder_type == "angle"
        assert loader.get_batch_count() == 0
        assert list(loader) == []


@pytest.mark.parametrize("options", [{"batch_size": 0}, {"encoder_type": "unknown"}])
def test_bad_loader_options(options):
    with pytest.raises(ValueError, match=next(iter(options))):
        QuantumSQLLoader(DATABASE, QUERY, **options)
