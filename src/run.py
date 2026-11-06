"""Command-line entry point for the final experiment pipeline."""

from __future__ import annotations

import argparse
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
    args = parser.parse_args()
    config = load_config(args.config)
    if args.budget not in config["experiment"]["label_budgets"]:
        raise ValueError("budget must be one of the pre-registered label_budgets")

    # Delay the torch-dependent imports until the user actually runs a model;
    # documentation/configuration commands remain usable without torch.
    from src.cicids_runner import CICIDSChronologicalData, run_chronological, run_random_static_reference
    from src.continual import TrainingSettings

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
        result = run_random_static_reference(data=data, seed=seed, output_dir=output_dir, settings=settings)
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
                )
            )
        result = {"mode": "smoke", "runs": runs}
        (root / "smoke" / "summary.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    else:
        output_dir = root / "chronological" / args.method / f"budget-{args.budget}" / f"seed-{seed}"
        save_run_inputs(output_dir=output_dir, config_path=args.config)
        result = run_chronological(
            data=data, method_name=args.method, budget_rate=args.budget, seed=seed,
            output_dir=output_dir,
            settings=settings,
        )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

