"""Check both real Dask scheduling and the serial fallback."""

from functools import partial

import dask.dataframe as dd
import pandas as pd
import pytest
from dask.distributed import LocalCluster
from qiskit import QuantumCircuit

from qudet.compute import distributed
from qudet.encoders import IQPEncoder, StatevectorEncoder


@pytest.fixture
def samples():
    # Non-monotone labels expose accidental sorting during partitioning.
    return pd.DataFrame([[0.6, 0.8], [0.5, 0.3], [0.7, 0.1]], index=[3, 1, 2])


@pytest.mark.parametrize("n_workers", [1, 2, 4])
def test_serial_fallback(monkeypatch, samples, n_workers):
    monkeypatch.setattr(distributed, "HAS_DASK", False)
    encoder = StatevectorEncoder()
    processor = distributed.DistributedQuantumProcessor(encoder, n_workers)
    assert processor.client is None
    assert processor.n_workers == n_workers
    for data in (samples, samples.to_numpy()):
        assert processor.process_large_dataset(data) == [
            encoder.encode(row) for row in samples.to_numpy()
        ]
    processor.shutdown()


@pytest.mark.integration
def test_distributed_encoding(monkeypatch, samples):
    # Use an in-process cluster to exercise the scheduler without spawning test runners.
    monkeypatch.setattr(
        distributed,
        "LocalCluster",
        partial(LocalCluster, processes=False, dashboard_address=None, threads_per_worker=1),
    )
    encoder = IQPEncoder(n_qubits=2, reps=1)
    processor = distributed.DistributedQuantumProcessor(encoder, n_workers=2)
    try:
        assert processor.client is not None
        expected = [encoder.encode(row) for row in samples.to_numpy()]
        for data in (
            samples,
            samples.to_numpy(),
            dd.from_pandas(samples, npartitions=2, sort=False),
        ):
            circuits = processor.process_large_dataset(data)
            assert all(isinstance(circuit, QuantumCircuit) for circuit in circuits)
            assert circuits == expected
        assert processor.process_large_dataset(samples.iloc[:0]) == []
    finally:
        processor.shutdown()
    assert processor.client.status == "closed"


def test_invalid_worker_count():
    with pytest.raises(ValueError, match="n_workers"):
        distributed.DistributedQuantumProcessor(StatevectorEncoder(), n_workers=0)
