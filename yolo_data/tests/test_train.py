import json
import os
import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar

import numpy as np
import pytest
import yaml

from yolo_data.dataset import split_dataset, write_data_yaml
from yolo_data.images import write_image
from yolo_data.train import TrainConfig, check_dataset_yaml, main, resolve_device, train

CLASSES = ("talon",)


def _dataset(root: Path, groups: int = 12, frames: int = 4, bad_label: bool = False) -> Path:
    """`split` çıktısı düzeninde küçük bir veri seti ve data.yaml üretir; yaml yolunu döndürür."""
    raw = root / "raw"
    for g in range(groups):
        for f in range(frames):
            stem = f"klip{g:02d}_{f * 30:06d}"
            write_image(raw / f"{stem}.jpg", np.zeros((64, 64, 3), dtype=np.uint8))
            (raw / f"{stem}.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    if bad_label:
        (raw / "klip00_000000.txt").write_text("0 7 0.5 0.2 0.2\n", encoding="utf-8")
        split_dir = root / "dataset"
        # bozuk etiketli bir bölme elle kurulur (split aracı bozuk etiketi zaten reddeder)
        for kind in ("images", "labels"):
            for part in ("train", "val"):
                (split_dir / kind / part).mkdir(parents=True, exist_ok=True)
        for i, path in enumerate(sorted(raw.glob("*.jpg"))[:10]):
            part = "val" if i % 5 == 0 else "train"
            (split_dir / "images" / part / path.name).write_bytes(path.read_bytes())
            label = raw / f"{path.stem}.txt"
            (split_dir / "labels" / part / label.name).write_text(
                label.read_text(encoding="utf-8"), encoding="utf-8"
            )
        write_data_yaml(split_dir / "data.yaml", CLASSES, with_test=False)
    else:
        split_dataset(raw, root / "dataset", seed=0)
        write_data_yaml(root / "dataset" / "data.yaml", CLASSES)
    return root / "dataset" / "data.yaml"


class FakeYolo:
    """Ultralytics `YOLO`'nun eğitim arayüzünü taklit eder; ağırlık dosyası üretir."""

    instances: ClassVar[list["FakeYolo"]] = []

    def __init__(self, weights: str) -> None:
        self.weights = weights
        self.train_kwargs: dict[str, Any] = {}
        self.trainer = SimpleNamespace(best=None)
        FakeYolo.instances.append(self)

    def train(self, **kwargs: Any) -> SimpleNamespace:
        self.train_kwargs = kwargs
        best = Path(kwargs["project"]) / kwargs["name"] / "weights" / "best.pt"
        best.parent.mkdir(parents=True, exist_ok=True)
        best.write_bytes(b"agirliklar")
        self.trainer = SimpleNamespace(best=best)
        return SimpleNamespace(
            results_dict={"metrics/mAP50(B)": 0.91, "metrics/recall(B)": 0.88, "fitness": 0.7}
        )


class FakeYoloWithoutWeights(FakeYolo):
    """Eğitim bitiyor ama `best.pt` yazılmıyor (ör. eğitim erken kesildi)."""

    def train(self, **kwargs: Any) -> SimpleNamespace:
        self.train_kwargs = kwargs
        self.trainer = SimpleNamespace(best=Path(kwargs["project"]) / "yok" / "best.pt")
        return SimpleNamespace(results_dict={})


class FakeYoloWithoutMetrics(FakeYolo):
    """Ultralytics çoklu GPU (DDP) eğitiminde metrik nesnesi yerine `None` döndürebilir."""

    def train(self, **kwargs: Any) -> None:  # type: ignore[override]
        super().train(**kwargs)


@pytest.fixture(autouse=True)
def _reset_fake() -> None:
    FakeYolo.instances.clear()


# ---------------------------------------------------------------- cihaz ve ayar


@pytest.mark.parametrize(
    ("requested", "cuda", "expected"),
    [
        ("auto", True, "0"),
        ("auto", False, "cpu"),
        ("cpu", True, "cpu"),
        ("0", False, "0"),
        ("0,1", True, "0,1"),
    ],
)
def test_device_resolution(requested, cuda, expected):
    assert resolve_device(requested, cuda_available=cuda) == expected


def test_device_resolution_rejects_unknown_devices():
    with pytest.raises(ValueError, match="cihaz"):
        resolve_device("tpu", cuda_available=True)


@pytest.mark.parametrize(
    "kwargs",
    [{"epochs": 0}, {"imgsz": 0}, {"batch": 0}, {"workers": -1}, {"patience": -1}],
)
def test_invalid_train_config_is_rejected(tmp_path: Path, kwargs):
    with pytest.raises(ValueError):
        TrainConfig(data=tmp_path / "data.yaml", **kwargs)


def test_autobatch_minus_one_is_allowed(tmp_path: Path):
    assert TrainConfig(data=tmp_path / "data.yaml", batch=-1).batch == -1


# ---------------------------------------------------------------- veri seti kontrolü


def test_dataset_check_counts_images_and_accepts_a_clean_dataset(tmp_path: Path):
    data = _dataset(tmp_path)
    check = check_dataset_yaml(data)
    assert check.train_images > 0
    assert check.val_images > 0
    assert check.class_names == CLASSES


def test_dataset_check_reports_missing_yaml_and_missing_split_folders(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        check_dataset_yaml(tmp_path / "yok.yaml")
    data = _dataset(tmp_path)
    (
        data.parent / "images" / "val" / next(iter((data.parent / "images" / "val").iterdir())).name
    ).unlink()
    for path in (data.parent / "images" / "val").iterdir():
        path.unlink()
    with pytest.raises(ValueError, match="val"):
        check_dataset_yaml(data)


def test_dataset_check_refuses_label_problems_before_any_training(tmp_path: Path):
    data = _dataset(tmp_path / "x", bad_label=True)
    with pytest.raises(ValueError, match="etiket"):
        check_dataset_yaml(data)


def test_dataset_check_requires_a_consistent_class_count(tmp_path: Path):
    data = _dataset(tmp_path)
    content = yaml.safe_load(data.read_text(encoding="utf-8"))
    content["nc"] = 3
    data.write_text(yaml.safe_dump(content), encoding="utf-8")
    with pytest.raises(ValueError, match="nc"):
        check_dataset_yaml(data)


def test_dataset_check_resolves_splits_against_the_path_key(tmp_path: Path):
    data = _dataset(tmp_path)
    content = yaml.safe_load(data.read_text(encoding="utf-8"))
    elsewhere = tmp_path / "baska" / "data.yaml"
    elsewhere.parent.mkdir()
    elsewhere.write_text(yaml.safe_dump(content | {"path": str(data.parent)}), encoding="utf-8")
    assert check_dataset_yaml(elsewhere).train_images > 0


@pytest.mark.parametrize("entry", [["images/train"], 3])
def test_dataset_check_requires_folder_paths_for_the_splits(tmp_path: Path, entry):
    data = _dataset(tmp_path)
    content = yaml.safe_load(data.read_text(encoding="utf-8")) | {"train": entry}
    data.write_text(yaml.safe_dump(content), encoding="utf-8")
    with pytest.raises(ValueError, match="train"):
        check_dataset_yaml(data)


@pytest.mark.parametrize("split", ["train", "val"])
def test_dataset_check_requires_both_splits_in_the_yaml(tmp_path: Path, split: str):
    data = _dataset(tmp_path)
    content = yaml.safe_load(data.read_text(encoding="utf-8"))
    del content[split]
    data.write_text(yaml.safe_dump(content), encoding="utf-8")
    with pytest.raises(ValueError, match=f"`{split}` yolu yok"):
        check_dataset_yaml(data)


def test_dataset_check_explains_a_split_path_without_an_images_folder(tmp_path: Path):
    data = _dataset(tmp_path)
    for split in ("train", "val"):
        shutil.copytree(data.parent / "images" / split, tmp_path / "duz" / split)
    flat = tmp_path / "duz" / "data.yaml"
    flat.write_text(yaml.safe_dump({"train": "train", "val": "val", "names": ["talon"]}), "utf-8")
    with pytest.raises(ValueError, match="images"):
        check_dataset_yaml(flat)


# ---------------------------------------------------------------- eğitim akışı


def _config(tmp_path: Path, data: Path, **overrides: Any) -> TrainConfig:
    base: dict[str, Any] = {
        "data": data,
        "model": "yolo11n.pt",
        "epochs": 3,
        "imgsz": 64,
        "batch": 4,
        "device": "cpu",
        "workers": 0,
        "project": tmp_path / "runs",
        "name": "deneme",
        "export_dir": tmp_path / "model",
    }
    return TrainConfig(**(base | overrides))


def test_train_passes_the_settings_to_ultralytics_and_exports_the_best_weights(tmp_path: Path):
    data = _dataset(tmp_path)
    result = train(_config(tmp_path, data), yolo_factory=FakeYolo)
    kwargs = FakeYolo.instances[0].train_kwargs
    assert FakeYolo.instances[0].weights == "yolo11n.pt"
    assert kwargs["data"] == str(data)
    assert (kwargs["epochs"], kwargs["imgsz"], kwargs["batch"], kwargs["device"]) == (
        3,
        64,
        4,
        "cpu",
    )
    assert (kwargs["workers"], kwargs["seed"], kwargs["name"]) == (0, 0, "deneme")
    assert result.exported == tmp_path / "model" / "best.pt"
    assert result.exported.read_bytes() == b"agirliklar"
    assert result.metrics["metrics/mAP50(B)"] == 0.91


def test_train_writes_metadata_next_to_the_exported_model(tmp_path: Path):
    data = _dataset(tmp_path)
    train(_config(tmp_path, data), yolo_factory=FakeYolo)
    meta = json.loads((tmp_path / "model" / "best.json").read_text(encoding="utf-8"))
    assert meta["base_model"] == "yolo11n.pt"
    assert meta["epochs"] == 3
    assert meta["class_names"] == ["talon"]
    assert meta["metrics"]["metrics/mAP50(B)"] == 0.91
    assert meta["dataset"]["train_images"] > 0
    assert "created" in meta
    assert "ultralytics" in meta["versions"]
    assert "git_commit" in meta


def test_existing_model_is_backed_up_not_overwritten(tmp_path: Path):
    data = _dataset(tmp_path)
    export = tmp_path / "model"
    export.mkdir()
    (export / "best.pt").write_bytes(b"eski model")
    train(_config(tmp_path, data), yolo_factory=FakeYolo)
    backups = list(export.glob("best.*.pt"))
    assert len(backups) == 1
    assert backups[0].read_bytes() == b"eski model"
    assert (export / "best.pt").read_bytes() == b"agirliklar"


def test_backups_made_within_the_same_second_do_not_overwrite_each_other(tmp_path: Path):
    data = _dataset(tmp_path)
    export = tmp_path / "model"
    export.mkdir()
    same_moment = 1_700_000_000
    for old_model in (b"birinci", b"ikinci"):
        (export / "best.pt").write_bytes(old_model)
        os.utime(export / "best.pt", (same_moment, same_moment))
        train(_config(tmp_path, data), yolo_factory=FakeYolo)
    assert sorted(p.read_bytes() for p in export.glob("best.*.pt")) == [b"birinci", b"ikinci"]


def test_missing_weights_are_reported_before_the_existing_model_is_touched(tmp_path: Path):
    data = _dataset(tmp_path)
    export = tmp_path / "model"
    export.mkdir()
    (export / "best.pt").write_bytes(b"eski model")
    with pytest.raises(FileNotFoundError, match=r"best\.pt"):
        train(_config(tmp_path, data), yolo_factory=FakeYoloWithoutWeights)
    assert (export / "best.pt").read_bytes() == b"eski model"
    assert list(export.glob("best.*.pt")) == []


def test_training_without_returned_metrics_still_exports_the_model(tmp_path: Path):
    data = _dataset(tmp_path)
    result = train(_config(tmp_path, data), yolo_factory=FakeYoloWithoutMetrics)
    assert result.metrics == {}
    assert result.exported is not None
    meta = json.loads((tmp_path / "model" / "best.json").read_text(encoding="utf-8"))
    assert meta["metrics"] == {}


def test_training_without_export_dir_leaves_the_weights_in_the_run_folder(tmp_path: Path):
    data = _dataset(tmp_path)
    result = train(_config(tmp_path, data, export_dir=None), yolo_factory=FakeYolo)
    assert result.exported is None
    assert result.best_weights.is_file()


def test_train_fails_before_training_when_the_dataset_is_bad(tmp_path: Path):
    data = _dataset(tmp_path / "x", bad_label=True)
    with pytest.raises(ValueError, match="etiket"):
        train(_config(tmp_path, data), yolo_factory=FakeYolo)
    assert not FakeYolo.instances  # model hiç oluşturulmadı


def test_cli_trains_with_an_injected_factory_and_reports_errors(tmp_path: Path, capsys):
    data = _dataset(tmp_path)
    options = {
        "--data": data,
        "--model": "yolo11n.pt",
        "--epochs": 2,
        "--imgsz": 64,
        "--batch": 4,
        "--device": "cpu",
        "--workers": 0,
        "--project": tmp_path / "runs",
        "--name": "cli",
        "--export-dir": tmp_path / "model",
    }
    args = [str(part) for pair in options.items() for part in pair]
    assert main(args, yolo_factory=FakeYolo) == 0
    assert "best.pt" in capsys.readouterr().out
    assert main(["--data", str(tmp_path / "yok.yaml")], yolo_factory=FakeYolo) == 1
    assert "hata" in capsys.readouterr().err


# ---------------------------------------------------------------- gerçek Ultralytics (yavaş)


@pytest.mark.slow
def test_real_ultralytics_trains_one_epoch_on_a_tiny_dataset(tmp_path: Path):
    """Uçtan uca: gerçek YOLO ile 1 epoch. Ağırlık indirmek için ağ ve ~1 dk gerekir (`-m slow`)."""
    rng = np.random.default_rng(0)
    raw = tmp_path / "raw"
    for g in range(12):
        for f in range(3):
            image = rng.integers(0, 40, (96, 96, 3), dtype=np.uint8)
            image[30:60, 30:70] = 255
            stem = f"klip{g:02d}_{f * 30:06d}"
            write_image(raw / f"{stem}.jpg", image)
            (raw / f"{stem}.txt").write_text(
                f"0 {50 / 96} {45 / 96} {40 / 96} {30 / 96}\n", encoding="utf-8"
            )
    split_dataset(raw, tmp_path / "ds", seed=0)
    write_data_yaml(tmp_path / "ds" / "data.yaml", CLASSES)
    config = TrainConfig(
        data=tmp_path / "ds" / "data.yaml",
        model="yolo11n.pt",
        epochs=1,
        imgsz=64,
        batch=4,
        device="cpu",
        workers=0,
        project=tmp_path / "runs",
        name="gercek",
        export_dir=tmp_path / "model",
        plots=False,
    )
    result = train(config)
    assert result.exported is not None
    assert result.exported.stat().st_size > 100_000
    assert json.loads((tmp_path / "model" / "best.json").read_text(encoding="utf-8"))["epochs"] == 1
