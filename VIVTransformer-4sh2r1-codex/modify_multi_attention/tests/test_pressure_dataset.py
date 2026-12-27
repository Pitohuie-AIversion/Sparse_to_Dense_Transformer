"""Regression tests for case/time indexing and shared timestamps."""

from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.dataset import PressureDataset


def make_dataset(tmp_path, times):
    x = torch.arange(2 * 3 * 20 * 20, dtype=torch.float32).reshape(2, 3, 20, 20).transpose(-1, -2)
    y = torch.arange(2 * 3 * 200 * 200, dtype=torch.float32).reshape(2, 3, 200, 200).transpose(-1, -2)
    path = tmp_path / "pressure.pt"
    torch.save({"in_pressure": x, "pressure": y, "time_steps": times}, path)
    return PressureDataset(path)


def test_shared_axis_and_noncontiguous_fields(tmp_path):
    ds = make_dataset(tmp_path, torch.arange(3))
    assert ds.time_steps.shape == (2, 3)
    assert np.shares_memory(ds.time_steps[0], ds.time_steps[1])
    assert len(ds) == 6
    x, y, t = ds[-1]
    assert t == 2
    assert torch.equal(x, ds.in_pressures[1, 2].flatten())
    assert torch.equal(y, ds.pressures[1, 2].flatten())
    for index in (-7, 6):
        with pytest.raises(IndexError):
            ds[index]


def test_per_case_times(tmp_path):
    ds = make_dataset(tmp_path, torch.arange(6).reshape(2, 3))
    assert [ds[i][2] for i in range(len(ds))] == list(range(6))


def test_incompatible_time_axis(tmp_path):
    with pytest.raises(ValueError, match="time_steps"):
        make_dataset(tmp_path, torch.arange(2))


def test_augmentation_is_training_only_and_uses_2d_images(tmp_path):
    from data.dataloader import CustomSubset
    from data.transforms import RandomFlip

    ds = make_dataset(tmp_path, torch.arange(3))
    train = CustomSubset(ds, [1, 4], transform=RandomFlip(p=1))
    val = CustomSubset(ds, [1])
    assert train.dataset.in_pressures is ds.in_pressures
    x, y, t = val[0]
    assert torch.equal(x, ds.in_pressures[0, 1].flatten())
    assert torch.equal(y, ds.pressures[0, 1].flatten())
    for augmented in (train[0], next(iter(torch.utils.data.DataLoader(train, batch_size=1)))):
        assert torch.equal(augmented[0].flatten(), x.flip(0))
        assert torch.equal(augmented[1].flatten(), y.flip(0))
        assert augmented[2] == t


@pytest.mark.parametrize("crop_size", [None, [128, 128]])
def test_adaptive_loaders_keep_model_dimensions(tmp_path, crop_size):
    from data.dataloader import get_adaptive_loaders

    make_dataset(tmp_path, torch.arange(3))
    config = {"data": {
        "path": str(tmp_path / "pressure.pt"), "batch_size": 2,
        "use_augmentation": True, "crop_size": crop_size, "num_workers": 0,
    }}
    train, val, test = get_adaptive_loaders(config)
    assert train.num_workers == 0
    assert val.dataset.dataset.transform is None
    assert test.dataset.dataset.transform is None
    x, y, _ = next(iter(train))
    assert x.shape == (2, 400)
    assert y.shape == (2, 40000)


@pytest.mark.parametrize("sequence", [False, True])
def test_reynolds_metadata_survives_file_close(tmp_path, sequence):
    import h5py
    from data.reynolds_dataset import ReynoldsFlowDataset

    path = tmp_path / "pressure.h5"
    x = np.arange(2 * 3 * 4 * 4).reshape(2, 3, 4, 4)
    with h5py.File(path, "w") as f:
        f["input_pressure"] = x
        f["output_pressure"] = -x
        f["reynolds_numbers"] = [10, 20]
        f["time_steps"] = np.arange(6).reshape(2, 3)
    ds = ReynoldsFlowDataset(path, use_time_sequence=sequence, sequence_length=2)
    assert ds.reynolds_numbers[1] == 20
    i, o, t = ds[-1]
    assert t == 5
    np.testing.assert_array_equal(i.numpy(), x[1, 2].flatten())
    np.testing.assert_array_equal(o.numpy(), -x[1, 2].flatten())


def test_reynolds_plain_tensor_has_default_times(tmp_path):
    from data.reynolds_dataset import ReynoldsFlowDataset

    path = tmp_path / "tensor.pt"
    torch.save(torch.zeros(2, 3, 4, 4), path)
    ds = ReynoldsFlowDataset(path)
    assert ds[4][2] == 1


def test_reynolds_input_only_and_invalid_sequence(tmp_path):
    from data.reynolds_dataset import ReynoldsFlowDataset

    path = tmp_path / "inputs.pt"
    torch.save({"in_pressure": torch.randn(2, 3, 4, 4)}, path)
    x, y, _ = ReynoldsFlowDataset(path)[0]
    assert torch.equal(x, y)
    with pytest.raises(ValueError, match="sequence_length"):
        ReynoldsFlowDataset(path, use_time_sequence=True, sequence_length=0)
