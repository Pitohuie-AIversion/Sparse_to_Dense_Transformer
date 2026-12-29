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


def _reynolds_file(path):
    x = torch.arange(2 * 5 * 8 * 8, dtype=torch.float32).reshape(2, 5, 8, 8)
    y = torch.arange(2 * 5 * 48 * 64, dtype=torch.float32).reshape(2, 5, 48, 64)
    data = dict(input_pressure=x, output_pressure=y, time_steps=torch.arange(10).reshape(2, 5),
                reynolds_numbers=torch.tensor([125, 250]))
    if path.suffix == ".h5":
        import h5py

        with h5py.File(path, "w") as h:
            for name, values in data.items():
                h.create_dataset(name, data=values.numpy(), compression="gzip")
    else:
        torch.save(data, path)


@pytest.mark.parametrize("extension", ["h5", "pt"])
def test_low_memory_matches_eager_across_spawn(tmp_path, extension):
    import inspect
    import pickle
    from data.reynolds_dataset import ReynoldsFlowDataset

    path = tmp_path / ("cases." + extension)
    _reynolds_file(path)
    options = dict(use_time_sequence=True, sequence_length=3)
    eager = ReynoldsFlowDataset(path, **options)
    streamed = ReynoldsFlowDataset(path, low_memory=True, **options)
    assert len(eager) == len(streamed) == 6
    assert streamed.get_spatial_dimensions() == (8, 8, 48, 64)
    assert list(streamed.reynolds_numbers) == [125, 250]
    for i in [-1, 0, 3, 1, 2, 4, 5]:
        torch.testing.assert_close(streamed[i], eager[i])
    if extension == "h5" or "mmap" in inspect.signature(torch.load).parameters:
        assert len(pickle.dumps(streamed)) < 8192
    loader = torch.utils.data.DataLoader(
        streamed, batch_size=2, num_workers=1, multiprocessing_context="spawn"
    )
    batches = list(loader)
    assert len(batches) == 3
    for batch, expected in zip(batches, torch.utils.data.DataLoader(eager, batch_size=2)):
        torch.testing.assert_close(batch, expected)
    streamed.close()
    torch.testing.assert_close(streamed[2], eager[2])
    streamed.close()


def test_low_memory_hdf5_only_reads_requested_frames(tmp_path, monkeypatch):
    import h5py
    from data.dataloader import get_adaptive_loaders

    path = tmp_path / "cases.h5"
    _reynolds_file(path)
    reads = []
    original = h5py.Dataset.__getitem__

    def record(field, selection, *args, **kwargs):
        if field.name in ("/input_pressure", "/output_pressure"):
            reads.append((field.name, selection))
        return original(field, selection, *args, **kwargs)

    monkeypatch.setattr(h5py.Dataset, "__getitem__", record)
    config = {"reynolds_data": {"enabled": True, "path": str(path), "low_memory": True},
              "data": {"batch_size": 1, "num_workers": 0}}
    train, val, test = get_adaptive_loaders(config)
    ds = train.dataset.dataset
    assert ds is val.dataset.dataset is test.dataset.dataset
    assert reads == []
    assert ds[6][2] == 6
    assert reads == [("/input_pressure", (1, 1)), ("/output_pressure", (1, 1))]
    ds.close()


def test_low_memory_legacy_pt_matches_default_loader(tmp_path):
    import pickle
    from data.reynolds_dataset import ReynoldsFlowDataset

    path = tmp_path / "legacy.pt"
    values = torch.arange(12).reshape(1, 3, 2, 2)
    torch.save(values, path, _use_new_zipfile_serialization=False)
    # Some PyTorch versions reject non-ZIP checkpoints with the default
    # weights-only loader. Preserve that policy even in low-memory mode.
    try:
        torch.load(path, map_location="cpu")
    except pickle.UnpicklingError:
        with pytest.raises(pickle.UnpicklingError):
            ReynoldsFlowDataset(path, low_memory=True)
        return
    ds = ReynoldsFlowDataset(path, low_memory=True)
    x, y, t = ds[-1]
    assert t == 2
    torch.testing.assert_close(x, values[0, -1].flatten())
    torch.testing.assert_close(y, x)


def test_load_without_mmap_keyword_support(tmp_path, monkeypatch):
    from data.reynolds_dataset import ReynoldsFlowDataset

    path = tmp_path / "plain.pt"
    values = torch.arange(12).reshape(1, 3, 2, 2)
    torch.save(values, path)
    original = torch.load

    def load(path, map_location):
        return original(path, map_location=map_location)

    monkeypatch.setattr(torch, "load", load)
    ds = ReynoldsFlowDataset(path, low_memory=True)
    torch.testing.assert_close(ds[0][0], values[0, 0].flatten())


@pytest.mark.parametrize("size", [0, (-1, 128), [128, 0]])
def test_pressure_augmentation_rejects_nonpositive_crops(size):
    from data.transforms import PressureAugmentation

    with pytest.raises(ValueError, match="positive"):
        PressureAugmentation(size)


def test_pressure_augmentation_accepts_square_and_iterable_sizes():
    from data.transforms import PressureAugmentation

    assert PressureAugmentation(128).crop.output_size == (128, 128)
    assert PressureAugmentation(iter((80, 128))).crop.output_size == (80, 128)


@pytest.mark.parametrize("turns", [0, 1])
def test_paired_crop_samples_one_physical_window(monkeypatch, turns):
    from data.transforms import PressureAugmentation

    aug = PressureAugmentation([128, 128])
    aug.flip.p = 0
    aug.noise.std = 0
    monkeypatch.setattr("random.randint", lambda a, b: turns)
    origins = iter((19, 29))
    monkeypatch.setattr(torch, "randint", lambda *args: torch.tensor([next(origins)]))
    # Values encode physical x at cell centres on the same 200-unit domain.
    fields = [(torch.arange(n) + 0.5).expand(n, n) * (200 / n) for n in (20, 200)]
    for n, field in zip((20, 200), aug(fields)):
        pos = (torch.arange(n) + 0.5) * (128 / n)
        expected = 29 + pos[None, :] if turns == 0 else 200 - (19 + pos[:, None])
        torch.testing.assert_close(field, expected.expand(n, n), rtol=1e-6, atol=3e-5)


@pytest.mark.parametrize("extension", ["h5", "pt"])
@pytest.mark.parametrize("low_memory", [False, True])
def test_reynolds_augmentation_is_train_only(tmp_path, extension, low_memory):
    from data.dataloader import get_adaptive_loaders

    path = tmp_path / ("cases." + extension)
    _reynolds_file(path)
    cfg = {
        "reynolds_data": {"enabled": True, "path": str(path), "low_memory": low_memory},
        "data": {"batch_size": 2, "num_workers": 0, "use_augmentation": True, "crop_size": [32, 32]},
    }
    torch.manual_seed(42)
    train, val, test = get_adaptive_loaders(cfg)
    torch.manual_seed(42)
    plain = get_adaptive_loaders(cfg, use_augmentation=False)
    base = val.dataset.dataset
    augmented = train.dataset.dataset
    try:
        assert augmented.transform is not None
        assert base is test.dataset.dataset and base.transform is None
        assert plain[0].dataset.dataset.transform is None
        if base.input_data is not None:
            assert augmented.input_data is base.input_data
            assert augmented.output_data is base.output_data
        for loader, original in zip((train, val, test), plain):
            assert loader.dataset.indices == original.dataset.indices
            x, y, t = loader.dataset[0]
            x0, y0, t0 = original.dataset[0]
            assert t == t0
            if loader is train:
                assert not torch.equal(x, x0)
                assert (x.shape, y.shape) == (x0.shape, y0.shape)
            else:
                torch.testing.assert_close((x, y), (x0, y0), rtol=0, atol=0)
    finally:
        for loader in (train, val, test, *plain):
            loader.dataset.dataset.close()


def test_retry_reuses_original_splits_and_transforms(tmp_path):
    from data.dataloader import get_adaptive_loaders, rebatch_loaders

    path = tmp_path / "cases.pt"
    _reynolds_file(path)
    cfg = {"reynolds_data": {"enabled": True, "path": str(path), "low_memory": True},
           "data": {"batch_size": 4, "num_workers": 0, "use_augmentation": True}}
    original = get_adaptive_loaders(cfg)
    retry = rebatch_loaders(original, batch_size=1)
    for before, after in zip(original, retry):
        assert before.batch_size == 4 and after.batch_size == 1
        assert before.dataset is after.dataset
        assert before.sampler is after.sampler
        assert before.collate_fn is after.collate_fn
        assert before.drop_last == after.drop_last
        assert sorted(batch[2].item() for batch in after) == sorted(before.dataset.indices)
