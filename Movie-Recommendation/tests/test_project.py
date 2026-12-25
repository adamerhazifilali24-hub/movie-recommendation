
from pathlib import Path
import yaml
import joblib


ROOT = Path(__file__).resolve().parents[1]


def test_params_file_exists():
    assert (ROOT / "params.yaml").exists()


def test_v2_max_features():
    with open(ROOT / "params.yaml", encoding="utf-8") as f:
        params = yaml.safe_load(f)

    assert params["train"]["max_features"] == 8000


def test_models_exist():
    params = yaml.safe_load(
        open(ROOT / "params.yaml", encoding="utf-8")
    )

    for name in ["tfidf", "lsa"]:
        model_path = ROOT / params["train"][f"{name}_model_path"]
        assert model_path.exists()
        model = joblib.load(model_path)
        assert "movies" in model
        assert "matrix" in model
