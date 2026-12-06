import numpy as np
import pytest

from szrel.perturb.faults import FaultSpec, apply_fault, channel_rms


@pytest.fixture
def signal():
    rng = np.random.default_rng(0)
    return rng.standard_normal((18, 256 * 30)) * 50.0


def test_zero_severity_is_identity(signal):
    out = apply_fault(signal, FaultSpec("channel_dropout", 0.0))
    np.testing.assert_array_equal(out, signal)


def test_dropout_is_monotone_in_severity(signal):
    counts = [
        int((apply_fault(signal, FaultSpec("channel_dropout", s)).std(axis=1) == 0).sum())
        for s in (0.0, 0.25, 0.5, 1.0)
    ]
    assert counts == sorted(counts) and counts[-1] > counts[0]


def test_faults_are_reproducible_from_seed(signal):
    spec = FaultSpec("gain", 0.7, seed=42)
    np.testing.assert_array_equal(apply_fault(signal, spec), apply_fault(signal, spec))
    other = FaultSpec("gain", 0.7, seed=43)
    assert not np.array_equal(apply_fault(signal, spec), apply_fault(signal, other))


def test_fault_does_not_mutate_input(signal):
    before = signal.copy()
    apply_fault(signal, FaultSpec("channel_dropout", 1.0))
    np.testing.assert_array_equal(signal, before)


def test_unknown_fault_name_is_rejected(signal):
    with pytest.raises(ValueError, match="unknown fault"):
        apply_fault(signal, FaultSpec("teleportation", 0.5))


def test_channel_rms_shape_and_value(signal):
    rms = channel_rms(signal, 4 * 256, 1 * 256)
    assert rms.shape[1] == 18
    assert np.allclose(rms[0], np.sqrt((signal[:, :4 * 256] ** 2).mean(axis=1)))
