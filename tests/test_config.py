from pathlib import Path

from src.run import load_config


def test_project_config_has_reproducibility_controls() -> None:
    config = load_config(Path("config.yaml"))

    assert config["data"]["split"] == "chronological"
    assert config["data"]["timestamp"]["timezone"] == "UTC"
    assert config["data"]["timestamp"]["order_by"] == [
        "timestamp_utc",
        "source_file",
        "original_row_order",
    ]
    assert config["data"]["stream"]["chunk_size"] == 20_000
    assert config["data"]["bootstrap"]["rule"] == "first_full_chunk_with_at_least_100_attacks"
    assert config["experiment"]["methods"] == ["static", "experience_replay", "ssf"]
    assert config["experiment"]["label_budgets"] == [0.001, 0.01, 0.05]
    assert config["experiment"]["label_budget_policy"]["carry"] == "fractional_only"
    assert config["experiment"]["label_budget_policy"]["unused_whole_labels"] == "expire_at_chunk_end"
    assert config["protocol"]["order"] == "test_then_update"
    assert config["protocol"]["label_delay"] == "one_chunk"
    assert config["preprocessing"]["fit_scope"] == "labeled_bootstrap_prefix_only"
    assert config["preprocessing"]["updates_after_bootstrap"] == "disabled"
    assert config["model"]["name"] == "ssf_compatible_autoencoder_classifier"
    assert config["model"]["architecture"] == [82, 32, 16, 32, 82, 1]
    assert config["model"]["prediction_threshold"] == 0.5
    assert config["model"]["memory"]["replay"]["replacement"] == "FIFO"
    assert config["random_reference"]["split"] == "stratified_random"
    assert len(config["seeds"]) > 1

