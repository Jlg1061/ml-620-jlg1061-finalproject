"""Run author SSF components on the project's chronological CICIDS2017 stream."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from dataclasses import replace
from pathlib import Path

import torch

from src.author_ssf import author_method_factory, backend_signature, load_author_components
from src.cicids_runner import CICIDSChronologicalData, run_chronological
from src.continual import TrainingSettings
from src.run import load_config, save_run_inputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--author-dir", type=Path, default=Path("third_party/ssf-audit"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/cicids2017/author-components"))
    parser.add_argument("--budget", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--smoke", action="store_true", help="run the bounded implementation check")
    parser.add_argument("--resume", action="store_true", help="resume an existing run of this backend")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.budget not in config["experiment"]["label_budgets"]:
        parser.error("budget must be one of the configured label budgets")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but PyTorch cannot access a CUDA GPU")
    seed = args.seed if args.seed is not None else config["seed"]
    training, ssf = config["model"]["training"], config["model"]["ssf"]
    settings = TrainingSettings(
        batch_size=training["batch_size"], learning_rate=config["model"]["optimizer"]["learning_rate"],
        bootstrap_epochs=training["bootstrap_epochs"], update_epochs=training["update_epochs"],
        temperature=training["infonce_temperature"], threshold=config["model"]["prediction_threshold"],
        lwf_lambda=training["lwf_lambda"], new_sample_weight=training["new_sample_weight"],
        replay_sample_size=config["model"]["memory"]["replay"]["sample_size"],
        mask_bins=ssf["histogram_bins"], mask_steps=ssf["mask_optimization_steps"],
        old_mask_learning_rate=ssf["old_mask_learning_rate"],
        new_mask_learning_rate=ssf["new_mask_learning_rate"], drift_p_value=ssf["drift_p_value"],
    )
    chunks, tail = None, None
    if args.smoke:
        smoke = config["smoke_test"]
        settings = replace(settings, bootstrap_epochs=smoke["bootstrap_epochs"], update_epochs=smoke["update_epochs"],
                           max_training_examples=smoke["max_training_examples"], mask_steps=smoke["mask_optimization_steps"])
        chunks, tail = set(smoke["chunks"]), smoke["bootstrap_tail_rows"]
        output = args.output_dir / "smoke" / "ssf"
    else:
        output = args.output_dir / "chronological" / "ssf" / f"budget-{args.budget}" / f"seed-{seed}"

    manifest = Path("docs/cicids2017-chunk-audit.csv")
    if args.resume:
        for original, saved in ((args.config, output / "config.yaml"), (manifest, output / "chunk-manifest.csv")):
            if not saved.is_file() or original.read_bytes() != saved.read_bytes():
                raise ValueError(f"resume input differs from saved run input: {original}")
    elif output.exists() and any(output.iterdir()):
        raise FileExistsError(f"output directory is not empty: {output}; use --resume or another --output-dir")

    # The author utilities import matplotlib; keep its cache inside the workspace.
    cache = Path("results/cicids2017/matplotlib-cache").resolve()
    cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(cache))
    author = load_author_components(args.author_dir)
    data = CICIDSChronologicalData(Path(config["data"]["root"]),
                                   excluded_columns=config["features"]["exclude"],
                                   chunk_size=config["data"]["stream"]["chunk_size"])
    if not args.resume:
        save_run_inputs(output_dir=output, config_path=args.config)
    result = run_chronological(
        data=data, method_name="ssf", budget_rate=args.budget, seed=seed, output_dir=output, settings=settings,
        evaluation_chunk_ids=chunks, smoke_bootstrap_tail=tail, device=args.device,
        checkpoint=True, resume=args.resume,
        input_fingerprint={str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in (args.config, manifest)},
        method_factory=author_method_factory(author), backend_signature=backend_signature(),
        memory_sample_size=None if args.smoke else config["model"]["memory"].get("initial_sample_size"),
        memory_sample_seed=config["model"]["memory"].get("sampling_seed", 42),
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
