from __future__ import annotations

import csv
import importlib.util
import json
import shutil
import tarfile
from pathlib import Path

import pytest
import torch

from examples.derivatives.train_mlp import MLP

ROOT = Path(__file__).resolve().parents[2]


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


paper1 = _load_module("paper1_repro", ROOT / "scripts" / "regenerate_paper1_accuracy.py")
fit_aifeyn = _load_module("paper1_fit_aifeyn", ROOT / "examples" / "derivatives" / "fit_aifeyn.py")
run_aifeyn_suite = _load_module(
    "paper1_run_aifeyn_suite",
    ROOT / "examples" / "derivatives" / "run_aifeyn_suite.py",
)
paper_metrics = _load_module(
    "paper1_derivative_metrics",
    ROOT / "examples" / "derivatives" / "build_adam_nestynet_paper_metrics.py",
)
source_identity = _load_module(
    "paper1_source_identity", ROOT / "scripts" / "paper1_source_identity.py"
)
release_manifest = _load_module(
    "paper1_release_manifest", ROOT / "scripts" / "paper1_release_manifest.py"
)
CURRENT_TRAINING_SOURCE_IDENTITY = source_identity.build_training_source_identity(ROOT)


def _make_suite(tmp_path: Path, count: int = 2):
    model_dir = tmp_path / "models"
    data_dir = tmp_path / "data"
    model_dir.mkdir()
    data_dir.mkdir()
    results = []
    tensor_values = {}
    configuration = {"jobs": 2, **paper1.DECLARED_SUITE_CONFIGURATION}
    for index in range(count):
        equation = f"pb{index:03d}_case"
        stem = f"{equation}_data"
        model_path = model_dir / f"{stem}.pth"
        tensor = torch.tensor([float(index), float(index + 1)], dtype=torch.float64)
        tensor_values[model_path.name] = tensor.clone()
        checkpoint = {
            "format_version": 3,
            "source": "examples.derivatives.fit_aifeyn",
            "training_source_identity": CURRENT_TRAINING_SOURCE_IDENTITY,
            "data_path": f"data/{stem}.csv",
            "data_stem": stem,
            "model1_state_dict": {"weight": tensor},
            "model2_state_dict": {"weight": tensor + 2.0},
            "fit_y_link": "asinh" if index == count - 1 else None,
            "fit_y_link_scale": 0.5 if index == count - 1 else 1.0,
            "best_epoch": 10 + index,
            "best_train_loss": 1e-10 + index * 1e-12,
            "best_val_loss": 2e-10 + index * 1e-12,
        }
        checkpoint.update(
            {
                checkpoint_key: configuration[summary_key]
                for summary_key, checkpoint_key in (
                    paper1.SUITE_CONFIGURATION_CHECKPOINT_KEYS.items()
                )
            }
        )
        torch.save(checkpoint, model_path)
        (data_dir / f"{stem}.csv").write_text("y,x0\n0,0\n", encoding="utf-8")
        (data_dir / f"{equation}_metadata.txt").write_text(
            "formula_sympy:\nx0\n", encoding="utf-8"
        )
        results.append(
            {
                "equation": equation,
                "data_path": f"data/{stem}.csv",
                "checkpoint_path": f"nestynet_models/{model_path.name}",
                "success": True,
                "skipped": False,
                "error": None,
                **{
                    summary_key: checkpoint[checkpoint_key]
                    for summary_key, checkpoint_key in (
                        paper1.SUMMARY_RESULT_CHECKPOINT_KEYS.items()
                    )
                },
            }
        )
    summary = {
        "format_version": 2,
        "total_equations": count,
        "successful": count,
        "failed": 0,
        "skipped": 0,
        "training_source_identity": CURRENT_TRAINING_SOURCE_IDENTITY,
        "training_source_identity_verified_at_completion": True,
        "configuration": configuration,
        "results": results,
    }
    (model_dir / paper1.NESTYNET_SUITE_SUMMARY).write_text(
        json.dumps(summary), encoding="utf-8"
    )
    return model_dir, data_dir, tensor_values


def _make_source_tree(root: Path) -> None:
    for relative in source_identity.SOURCE_TREE_FILES:
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"source:{relative}\n", encoding="utf-8")
    (root / "nestynet").mkdir(parents=True, exist_ok=True)
    (root / "nestynet" / "core.py").write_text("VALUE = 1\n", encoding="utf-8")
    (root / "nestynet" / "kernel.cpp").write_text("int value = 1;\n", encoding="utf-8")


def _option_value(command: list[str], option: str) -> str:
    index = command.index(option)
    return command[index + 1]


def test_paper1_segment_count_is_consistent_across_launchers(monkeypatch, tmp_path):
    monkeypatch.delenv("NUM_SEGMENTS", raising=False)
    declared = paper1.DECLARED_SUITE_CONFIGURATION["num_segments"]

    fit_default = next(
        action.default
        for action in fit_aifeyn.build_parser()._actions
        if action.dest == "num_segments"
    )
    suite_default = next(
        action.default
        for action in run_aifeyn_suite.build_parser()._actions
        if action.dest == "num_segments"
    )

    captured = []

    def capture(command, **_kwargs):
        captured.append(command)

    monkeypatch.setattr(paper1, "run_command", capture)
    paper1.train_nestynet_suite(
        tmp_path / "data",
        tmp_path / "models",
        jobs=3,
        force=True,
        dry_run=True,
    )

    assert declared == 20
    assert fit_aifeyn.DEFAULT_NUM_SEGMENTS == declared
    assert run_aifeyn_suite.DEFAULT_NUM_SEGMENTS == declared
    assert fit_default == declared
    assert suite_default == declared
    assert len(captured) == 1
    assert int(_option_value(captured[0], "--num-segments")) == declared


def test_paper1_metrics_use_exact_contiguous_validation_slice():
    assert paper_metrics.DEFAULT_PAPER1_TRAIN_POINTS == 15000
    assert paper_metrics.DEFAULT_PAPER1_VAL_POINTS == 5000

    selected = paper_metrics.paper1_validation_slice(
        100_000,
        train_points=15000,
        val_points=5000,
    )
    assert selected == slice(15000, 20000)

    shortened = paper_metrics.paper1_validation_slice(
        100_000,
        train_points=15000,
        val_points=5000,
        max_samples=17,
    )
    assert shortened == slice(15000, 15017)

    with pytest.raises(ValueError, match="exceed the available data"):
        paper_metrics.paper1_validation_slice(
            19999,
            train_points=15000,
            val_points=5000,
        )


def test_publication_metric_commands_pin_training_validation_membership(tmp_path):
    commands = paper1.metric_commands(
        tmp_path / "data",
        tmp_path / "nestynet",
        tmp_path / "checkpoints",
        tmp_path / "outputs",
        max_equations=None,
        main_max_samples=5000,
        operator_max_samples=5000,
        gap_max_samples=5000,
    )

    assert len(commands) == 3
    for command in commands:
        assert _option_value(command, "--max_samples") == "5000"
        assert _option_value(command, "--ref_train_points") == "15000"
        assert _option_value(command, "--ref_val_points") == "5000"


def test_publication_baseline_commands_pin_training_validation_membership(
    monkeypatch,
    tmp_path,
):
    captured = []

    def capture(command, **_kwargs):
        captured.append(command)

    monkeypatch.setattr(paper1, "run_command", capture)
    paper1.train_baselines(
        tmp_path / "data",
        tmp_path / "checkpoints",
        ["pb000_case"],
        ["pb001_case"],
        jobs=2,
        force=False,
        dry_run=True,
    )

    assert len(captured) == 4
    for command in captured:
        assert _option_value(command, "--ndata_train") == "15000"
        assert _option_value(command, "--ndata_val") == "5000"


def test_public_provenance_describes_current_split_and_asinh_policy():
    provenance = (
        ROOT / "examples" / "derivatives" / "NESTYNET_FITS_PROVENANCE.md"
    ).read_text(encoding="utf-8")

    assert "15,000 contiguous training rows" in provenance
    assert "5,000 validation rows" in provenance
    assert "largest 1% of training targets" in provenance
    assert "at least 50% of squared-target" in provenance
    assert "`awful_fit` halt" in provenance
    assert "300-step probe" in provenance
    assert "float64, 5,000 contiguous training rows" not in provenance


def test_metric_builder_rejects_baseline_from_other_split(tmp_path):
    model = MLP(1, 2).double()
    adam_path = tmp_path / "stale_adam.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "input_dim": 1,
            "hidden_dim": 2,
            "split_policy": "contiguous",
            "ndata_train": 5000,
            "ndata_val": 5000,
            "target_transform": {"name": "identity"},
        },
        adam_path,
    )
    item = {"adam_path": adam_path}
    reference = {
        "fit_y_link": None,
        "checkpoint": {
            "split_policy": "contiguous",
            "ndata_train": 15000,
            "ndata_val": 5000,
        },
    }

    with pytest.raises(ValueError, match="incompatible data split"):
        paper_metrics.load_baseline_model_specs(item, reference)


def test_metric_builder_rejects_reference_from_other_split(tmp_path):
    reference = {
        "checkpoint": {
            "split_policy": "contiguous",
            "ndata_train": 5000,
            "ndata_val": 5000,
        },
    }

    with pytest.raises(ValueError, match="incompatible data split"):
        paper_metrics.validate_reference_model_split(
            reference,
            ndata_train=15000,
            ndata_val=5000,
            path=tmp_path / "stale_reference.pth",
        )


def test_training_source_identity_is_path_independent_and_code_sensitive(tmp_path):
    first = tmp_path / "private"
    second = tmp_path / "public"
    _make_source_tree(first)
    shutil.copytree(first, second)

    initial = source_identity.build_training_source_identity(first)
    assert source_identity.build_training_source_identity(second) == initial

    (second / "PAPER1_REPRODUCIBILITY.md").write_text("documentation only\n")
    (second / "nestynet" / ".DS_Store").write_bytes(b"local OS metadata")
    assert source_identity.build_training_source_identity(second) == initial

    plot_path = second / "examples" / "derivatives" / "plot_only.py"
    plot_path.write_text("PLOT = True\n", encoding="utf-8")
    finalizer_path = second / "scripts" / "regenerate_paper1_accuracy.py"
    finalizer_path.write_text("FINALIZE = True\n", encoding="utf-8")
    assert source_identity.build_training_source_identity(second) == initial

    fit_path = second / "examples" / "derivatives" / "fit_aifeyn.py"
    fit_path.write_text("FIT = 'changed'\n", encoding="utf-8")
    changed = source_identity.build_training_source_identity(second)
    assert changed["sha256"] != initial["sha256"]
    shutil.copy2(first / fit_path.relative_to(second), fit_path)
    assert source_identity.build_training_source_identity(second) == initial

    (second / "nestynet" / "core.py").write_text("VALUE = 2\n", encoding="utf-8")
    changed = source_identity.build_training_source_identity(second)
    assert changed["sha256"] != initial["sha256"]


def test_release_manifest_separates_training_and_release_source(tmp_path):
    training_source = tmp_path / "training_source"
    release_source = tmp_path / "release_source"
    _make_source_tree(training_source)
    shutil.copytree(training_source, release_source)
    (release_source / "nestynet" / "post_training_feature.py").write_text(
        "FEATURE = True\n", encoding="utf-8"
    )
    capsule = tmp_path / "paper1_source.tar.gz"
    with tarfile.open(capsule, mode="w:gz") as archive:
        for path in sorted(training_source.rglob("*")):
            archive.add(path, arcname=path.relative_to(training_source))

    manifest = release_manifest.build_release_manifest(
        release_root=release_source,
        training_source_root=training_source,
        capsule_path=capsule,
    )
    manifest_path = tmp_path / "paper1_release_manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    validated = release_manifest.validate_release_manifest(
        manifest_path,
        release_root=release_source,
        training_source_root=training_source,
    )
    assert (
        validated["artifact_training_source_identity"]["sha256"]
        != validated["release_source_identity"]["sha256"]
    )

    (release_source / "nestynet" / "post_training_feature.py").write_text(
        "FEATURE = False\n", encoding="utf-8"
    )
    with pytest.raises(RuntimeError, match="release_source_identity"):
        release_manifest.validate_release_manifest(
            manifest_path,
            release_root=release_source,
            training_source_root=training_source,
        )


def test_existing_checkpoint_from_other_source_requires_force(tmp_path):
    output_path = tmp_path / "stale.pth"
    torch.save(
        {
            "training_source_identity": {
                **CURRENT_TRAINING_SOURCE_IDENTITY,
                "sha256": "0" * 64,
            }
        },
        output_path,
    )

    with pytest.raises(RuntimeError, match="rerun with --force"):
        fit_aifeyn.fit_aifeyn(tmp_path / "missing.csv", output_path)


def test_self_contained_suite_validation_and_path_canonicalization(tmp_path):
    model_dir, data_dir, tensors = _make_suite(tmp_path)
    info = paper1.validate_nestynet_models(
        model_dir,
        data_dir,
        training_source_root=ROOT,
        expected_equations=2,
        limit=None,
        fetch_data=False,
        dry_run=False,
    )
    assert info["equations"] == ["pb000_case", "pb001_case"]
    assert info["asinh_equations"] == ["pb001_case"]

    paper1.canonicalize_nestynet_paths(model_dir, info["all_model_paths"])
    for model_path in info["all_model_paths"]:
        checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
        assert checkpoint["data_path"] == f"data/{model_path.stem}.csv"
        assert torch.equal(checkpoint["model1_state_dict"]["weight"], tensors[model_path.name])
    summary = json.loads((model_dir / paper1.NESTYNET_SUITE_SUMMARY).read_text())
    assert all(not result["data_path"].startswith("/") for result in summary["results"])
    assert all(not result["checkpoint_path"].startswith("/") for result in summary["results"])


def test_suite_validation_uses_explicit_frozen_training_source(tmp_path):
    model_dir, data_dir, _ = _make_suite(tmp_path)
    incompatible_release_source = tmp_path / "newer_release"
    _make_source_tree(incompatible_release_source)

    with pytest.raises(RuntimeError, match="does not match"):
        paper1.validate_nestynet_models(
            model_dir,
            data_dir,
            training_source_root=incompatible_release_source,
            expected_equations=2,
            limit=None,
            fetch_data=False,
            dry_run=False,
        )

    info = paper1.validate_nestynet_models(
        model_dir,
        data_dir,
        training_source_root=ROOT,
        expected_equations=2,
        limit=None,
        fetch_data=False,
        dry_run=False,
    )
    assert info["training_source_identity"] == CURRENT_TRAINING_SOURCE_IDENTITY


def test_suite_validation_rejects_incomplete_problem_ids(tmp_path):
    model_dir, data_dir, _ = _make_suite(tmp_path)
    (model_dir / "pb001_case_data.pth").rename(model_dir / "pb002_case_data.pth")
    with pytest.raises(RuntimeError, match="incomplete or duplicated"):
        paper1.validate_nestynet_models(
            model_dir,
            data_dir,
            training_source_root=ROOT,
            expected_equations=2,
            limit=None,
            fetch_data=False,
            dry_run=False,
        )


def test_suite_validation_accepts_resumed_checkpoints(tmp_path):
    model_dir, data_dir, _ = _make_suite(tmp_path)
    summary_path = model_dir / paper1.NESTYNET_SUITE_SUMMARY
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["results"][0]["skipped"] = True
    summary["skipped"] = 1
    summary_path.write_text(json.dumps(summary), encoding="utf-8")

    info = paper1.validate_nestynet_models(
        model_dir,
        data_dir,
        training_source_root=ROOT,
        expected_equations=2,
        limit=None,
        fetch_data=False,
        dry_run=False,
    )
    assert info["equations"] == ["pb000_case", "pb001_case"]


@pytest.mark.parametrize(
    ("field_path", "forged_value"),
    (
        (("skipped",), 1),
        (("results", 0, "equation"), "pb000_forged"),
        (("results", 0, "data_path"), "data/pb999_forged.csv"),
        (("results", 0, "checkpoint_path"), "nestynet_models/pb999_forged.pth"),
        (("configuration",), {}),
        (("training_source_identity", "sha256"), "0" * 64),
    ),
)
def test_suite_validation_rejects_forged_summary(
    tmp_path, field_path, forged_value
):
    model_dir, data_dir, _ = _make_suite(tmp_path)
    summary_path = model_dir / paper1.NESTYNET_SUITE_SUMMARY
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    target = summary
    for key in field_path[:-1]:
        target = target[key]
    target[field_path[-1]] = forged_value
    summary_path.write_text(json.dumps(summary), encoding="utf-8")

    with pytest.raises(RuntimeError):
        paper1.validate_nestynet_models(
            model_dir,
            data_dir,
            training_source_root=ROOT,
            expected_equations=2,
            limit=None,
            fetch_data=False,
            dry_run=False,
        )


def _write_metric(path: Path, checkpoint_suffix: str = ".pth", source: str = "reference_dir"):
    fieldnames = [
        "equation",
        "data_stem",
        "model_type",
        "checkpoint_path",
        "ref_comparison_accept",
        "reference_mod_source",
    ]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for equation in ("pb000_case", "pb001_case"):
            stem = f"{equation}_data"
            for family in ("adam", "adam_lbfgs", "nestynet"):
                checkpoint = (
                    f"nestynet_models/{stem}{checkpoint_suffix}"
                    if family == "nestynet"
                    else f"baseline_checkpoints/{family}/{equation}.pt"
                )
                writer.writerow(
                    {
                        "equation": equation,
                        "data_stem": stem,
                        "model_type": family,
                        "checkpoint_path": checkpoint,
                        "ref_comparison_accept": "True",
                        "reference_mod_source": source,
                    }
                )


def test_metric_policy_requires_native_paper1_models(tmp_path):
    metric = tmp_path / "metric.csv"
    _write_metric(metric)
    result = paper1.validate_metric_table(metric, {"pb000_case", "pb001_case"})
    assert result["equations"] == 2

    _write_metric(metric, checkpoint_suffix=".mod")
    with pytest.raises(RuntimeError, match="noncanonical Paper I NestyNet checkpoint"):
        paper1.validate_metric_table(metric, {"pb000_case", "pb001_case"})

    _write_metric(metric, source="reference_override_dir")
    with pytest.raises(RuntimeError, match="legacy reference override"):
        paper1.validate_metric_table(metric, {"pb000_case", "pb001_case"})


def test_native_fit_adaptor_handles_identity_and_asinh_without_sr_dependency():
    torch.manual_seed(17)
    _, _, base, _ = fit_aifeyn._build_dual_model(
        nxvars=2,
        nyvars=1,
        num_segments=3,
        model_scale=0.1,
        device=torch.device("cpu"),
    )
    x = torch.randn(4, 2, dtype=torch.float64)
    y = torch.randn(4, 1, dtype=torch.float64)
    prediction = base(x)

    identity = fit_aifeyn._make_fit_adaptor(
        base, nyvars=1, fit_y_link=None, fit_y_link_scale=1.0
    )
    identity_cache = identity.build_cache((x, y))
    assert torch.allclose(identity.residuals(identity_cache), y - prediction, atol=1e-14)

    scale = 0.7
    asinh = fit_aifeyn._make_fit_adaptor(
        base, nyvars=1, fit_y_link="asinh", fit_y_link_scale=scale
    )
    asinh_cache = asinh.build_cache((x, y))
    expected = torch.asinh(y / scale) - torch.asinh(prediction / scale)
    assert torch.allclose(asinh.residuals(asinh_cache), expected, atol=1e-14)


@pytest.mark.parametrize(("fit_y_link", "scale"), ((None, 1.0), ("asinh", 0.7)))
def test_native_fit_adaptor_passes_lm_jacobian_audit(fit_y_link, scale):
    torch.manual_seed(23)
    device = torch.device("cpu")
    _, _, base, _ = fit_aifeyn._build_dual_model(
        nxvars=2,
        nyvars=1,
        num_segments=3,
        model_scale=0.1,
        device=device,
    )
    provider = fit_aifeyn._make_fit_adaptor(
        base,
        nyvars=1,
        fit_y_link=fit_y_link,
        fit_y_link_scale=scale,
    )
    x = torch.randn(16, 2, dtype=torch.float64)
    y = (0.3 * x[:, :1] - 0.2 * x[:, 1:]).contiguous()
    train_loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(x, y),
        batch_size=len(x),
        shuffle=False,
    )
    x_validation = x + 10.0
    y_validation = (0.3 * x_validation[:, :1] - 0.2 * x_validation[:, 1:]).contiguous()
    validation_loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(x_validation, y_validation),
        batch_size=len(x_validation),
        shuffle=False,
    )
    optimizer = fit_aifeyn._make_lm_optimizer(
        provider,
        train_loader,
        validation_loader,
        device=device,
        lm_strategy="direct_solve",
        chisq_tol=1.0e-14,
        iter_info=None,
    )

    train_loss, validation_loss = optimizer.step()

    assert torch.isfinite(torch.as_tensor(train_loss))
    assert torch.isfinite(torch.as_tensor(validation_loss))


def test_declared_training_command_is_explicit(monkeypatch, tmp_path):
    captured = []
    monkeypatch.setattr(
        paper1,
        "run_command",
        lambda command, *, dry_run, log_path=None: captured.append((command, dry_run)),
    )
    paper1.train_nestynet_suite(
        tmp_path / "data",
        tmp_path / "models",
        jobs=8,
        force=False,
        dry_run=True,
    )
    assert len(captured) == 1
    command = captured[0][0]
    assert command[1].endswith("run_aifeyn_suite.py")
    for token in (
        "--start-id",
        "--end-id",
        "--epochs",
        "--chisq-tol",
        "--no-evidence",
        "--fit-link",
        "--asinh-loss-concentration-fraction",
        "--asinh-loss-concentration-threshold",
        "--asinh-probe-epochs",
        "--summary",
    ):
        assert token in command
    assert _option_value(command, "--ndata-train") == "15000"
    assert _option_value(command, "--ndata-val") == "5000"


def test_training_data_is_prepared_before_native_suite(monkeypatch, tmp_path):
    captured = []
    monkeypatch.setattr(
        paper1,
        "run_command",
        lambda command, *, dry_run, log_path=None: captured.append((command, dry_run)),
    )

    paper1.prepare_nestynet_training_data(
        tmp_path / "data",
        expected_equations=2,
        fetch_data=True,
        dry_run=True,
    )

    assert len(captured) == 1
    command, dry_run = captured[0]
    assert command[1].endswith("data/fetch_aif_data.py")
    assert command[-2:] == ["--output-dir", str(tmp_path / "data")]
    assert dry_run is True


def test_training_data_preparation_rejects_missing_data_without_fetch(tmp_path):
    with pytest.raises(FileNotFoundError, match="--fetch-data"):
        paper1.prepare_nestynet_training_data(
            tmp_path / "data",
            expected_equations=2,
            fetch_data=False,
            dry_run=False,
        )


def _make_manifest_fixture(tmp_path: Path):
    model_dir, data_dir, _ = _make_suite(tmp_path)
    nestynet_info = paper1.validate_nestynet_models(
        model_dir,
        data_dir,
        training_source_root=ROOT,
        expected_equations=2,
        limit=None,
        fetch_data=False,
        dry_run=False,
    )

    checkpoint_root = tmp_path / "baselines"
    layout = paper1.checkpoint_layout(checkpoint_root)
    for directory in layout.values():
        directory.mkdir(parents=True)
    for equation in nestynet_info["equations"]:
        (layout["adam"] / f"{equation}_adam.pt").write_bytes(b"adam")
        (layout["lbfgs"] / f"{equation}_adam_lbfgs.pt").write_bytes(b"lbfgs")
    for equation in nestynet_info["asinh_equations"]:
        (layout["asinh_adam"] / f"{equation}_adam.pt").write_bytes(b"asinh-adam")
        (layout["asinh_lbfgs"] / f"{equation}_adam_lbfgs.pt").write_bytes(
            b"asinh-lbfgs"
        )

    output_dir = tmp_path / "outputs"
    output_dir.mkdir()
    summary_path = output_dir / paper1.SUMMARY_FILE
    summary_path.write_text("{}\n", encoding="utf-8")
    summary_info = {
        "sha256": paper1.sha256_file(summary_path),
        "bytes": summary_path.stat().st_size,
    }
    for filename in paper1.PLOT_FILES:
        (output_dir / filename).write_bytes(f"plot:{filename}".encode())

    metric_info = {"synthetic_metric.csv": {"sha256": "1" * 64, "bytes": 1}}
    manifest = paper1.build_manifest(
        output_dir,
        checkpoint_root,
        nestynet_info,
        metric_info,
        summary_info,
    )
    manifest_path = output_dir / "paper1_accuracy_manifest.json"
    paper1.write_manifest(manifest_path, manifest)
    paper1.validate_manifest(
        output_dir,
        nestynet_info,
        metric_info,
        checkpoint_root=checkpoint_root,
    )
    return manifest_path, output_dir, checkpoint_root, nestynet_info, metric_info


@pytest.mark.parametrize(
    ("field_path", "forged_value"),
    (
        (("schema_version",), 1),
        (("data", "archive_sha256"), "0" * 64),
        (("nestynet_models", "count"), 1),
        (("nestynet_models", "asinh_equations"), []),
        (("nestynet_models", "training_configuration", "seed"), 999),
        (("training_source_identity", "sha256"), "0" * 64),
    ),
)
def test_manifest_validation_rejects_forged_semantics(
    tmp_path, field_path, forged_value
):
    manifest_path, output_dir, checkpoint_root, nestynet_info, metric_info = (
        _make_manifest_fixture(tmp_path)
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    target = manifest
    for key in field_path[:-1]:
        target = target[key]
    target[field_path[-1]] = forged_value
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(RuntimeError):
        paper1.validate_manifest(
            output_dir,
            nestynet_info,
            metric_info,
            checkpoint_root=checkpoint_root,
        )
