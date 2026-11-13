"""Command-line entry point for the final experiment pipeline."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from dataclasses import replace
from pathlib import Path

import yaml


def load_config(path: Path) -> dict:
    """Load and minimally validate the project configuration."""
    with path.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise ValueError("configuration must be a YAML mapping")
    return config


def save_run_inputs(*, output_dir: Path, config_path: Path) -> None:
    """Copy the immutable experiment inputs beside generated run artifacts."""
    output_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(config_path, output_dir / "config.yaml")
    manifest = Path("docs/cicids2017-chunk-audit.csv")
    if not manifest.is_file():
        raise FileNotFoundError(f"missing frozen chunk manifest: {manifest}")
    shutil.copy2(manifest, output_dir / "chunk-manifest.csv")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument(
        "--mode", choices=["chronological", "random-reference", "smoke"], default="chronological"
    )
    parser.add_argument("--method", choices=["static", "experience_replay", "ssf"], default="static")
    parser.add_argument("--budget", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--checkpoint", action="store_true", help="save resumable chronological checkpoints")
    parser.add_argument("--resume", action="store_true", help="resume an existing checkpointed chronological run")
    args = parser.parse_args()
    if args.resume:
        args.checkpoint = True
    if args.checkpoint and args.mode != "chronological":
        parser.error("checkpoints are supported for chronological runs only")
    config = load_config(args.config)
    if args.budget not in config["experiment"]["label_budgets"]:
        raise ValueError("budget must be one of the pre-registered label_budgets")

    # Delay the torch-dependent imports until the user actually runs a model;
    # documentation/configuration commands remain usable without torch.
    from src.cicids_runner import CICIDSChronologicalData, run_chronological, run_random_static_reference
    from src.continual import TrainingSettings
    import torch

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but PyTorch cannot access a CUDA GPU")

    training = config["model"]["training"]
    ssf = config["model"]["ssf"]
    settings = TrainingSettings(
        batch_size=training["batch_size"],
        learning_rate=config["model"]["optimizer"]["learning_rate"],
        bootstrap_epochs=training["bootstrap_epochs"],
        update_epochs=training["update_epochs"],
        temperature=training["infonce_temperature"],
        threshold=config["model"]["prediction_threshold"],
        lwf_lambda=training["lwf_lambda"],
        new_sample_weight=training["new_sample_weight"],
        replay_sample_size=config["model"]["memory"]["replay"]["sample_size"],
        mask_bins=ssf["histogram_bins"],
        mask_steps=ssf["mask_optimization_steps"],
        old_mask_learning_rate=ssf["old_mask_learning_rate"],
        new_mask_learning_rate=ssf["new_mask_learning_rate"],
        drift_p_value=ssf["drift_p_value"],
    )
    seed = args.seed if args.seed is not None else config["seed"]
    data = CICIDSChronologicalData(
        Path(config["data"]["root"]), excluded_columns=config["features"]["exclude"],
        chunk_size=config["data"]["stream"]["chunk_size"],
    )
    root = args.output_dir or Path(config["output"]["dir"]) / "cicids2017"

    if args.mode == "random-reference":
        output_dir = root / "random-reference"
        save_run_inputs(output_dir=output_dir, config_path=args.config)
        result = run_random_static_reference(data=data, seed=seed, output_dir=output_dir, settings=settings, device=args.device)
    elif args.mode == "smoke":
        smoke = config["smoke_test"]
        smoke_settings = replace(
            settings,
            bootstrap_epochs=smoke["bootstrap_epochs"], update_epochs=smoke["update_epochs"],
            max_training_examples=smoke["max_training_examples"], mask_steps=smoke["mask_optimization_steps"],
        )
        runs = []
        for method in config["experiment"]["methods"]:
            output_dir = root / "smoke" / method
            save_run_inputs(output_dir=output_dir, config_path=args.config)
            runs.append(
                run_chronological(
                    data=data, method_name=method, budget_rate=args.budget, seed=seed,
                    output_dir=output_dir, settings=smoke_settings,
                    evaluation_chunk_ids=set(smoke["chunks"]),
                    smoke_bootstrap_tail=smoke["bootstrap_tail_rows"],
                    device=args.device,
                )
            )
        result = {"mode": "smoke", "runs": runs}
        (root / "smoke" / "summary.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    else:
        output_dir = root / "chronological" / args.method / f"budget-{args.budget}" / f"seed-{seed}"
        if args.resume:
            for original, saved in ((args.config, output_dir / "config.yaml"),
                                    (Path("docs/cicids2017-chunk-audit.csv"), output_dir / "chunk-manifest.csv")):
                if not saved.is_file() or original.read_bytes() != saved.read_bytes():
                    raise ValueError(f"resume input differs from saved run input: {original}")
        else:
            if args.checkpoint and output_dir.exists() and any(output_dir.iterdir()):
                raise FileExistsError("checkpointed run output is not empty; use --resume or a new output directory")
            save_run_inputs(output_dir=output_dir, config_path=args.config)
        result = run_chronological(
            data=data, method_name=args.method, budget_rate=args.budget, seed=seed,
            output_dir=output_dir,
            settings=settings,
            device=args.device,
            checkpoint=args.checkpoint, resume=args.resume,
            input_fingerprint={str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                               for path in (args.config, Path("docs/cicids2017-chunk-audit.csv"))},
            memory_sample_size=config["model"]["memory"].get("initial_sample_size"),
            memory_sample_seed=config["model"]["memory"].get("sampling_seed", 42),
        )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

