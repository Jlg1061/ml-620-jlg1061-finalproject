import numpy as np
import pandas as pd
import pytest

from src.preprocessing import FixedBootstrapPreprocessor


def test_preprocessor_fits_bootstrap_once_and_preserves_future_schema(tmp_path) -> None:
    bootstrap = pd.DataFrame(
        {
            "duration": [0.0, 2.0, np.inf],
            "protocol": ["tcp", "udp", "tcp"],
        }
    )
    future = pd.DataFrame(
        {
            "duration": [np.inf, 101.0],
            "protocol": ["new-protocol", "tcp"],
        }
    )
    preprocessor = FixedBootstrapPreprocessor(["duration", "protocol"])

    transformed_bootstrap = preprocessor.fit_bootstrap(bootstrap).transform(bootstrap)
    transformed_future = preprocessor.transform(future)
    numeric = preprocessor.transformer_.named_transformers_["numeric"]
    assert numeric.named_steps["impute"].statistics_.tolist() == [1.0]
    assert transformed_bootstrap.shape[1] == transformed_future.shape[1]
    assert np.isfinite(transformed_future).all()

    with pytest.raises(RuntimeError, match="fixed"):
        preprocessor.fit_bootstrap(future)
    with pytest.raises(ValueError, match="unexpected"):
        preprocessor.transform(future.assign(leak=1))

    path = tmp_path / "preprocessor.joblib"
    preprocessor.save(path)
    restored = FixedBootstrapPreprocessor.load(path)
    np.testing.assert_allclose(restored.transform(future), transformed_future)
    assert path.with_suffix(".joblib.metadata.json").is_file()
