
from pathlib import Path

import joblib
import yaml

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PARAMS_PATH = PROJECT_ROOT / "params.yaml"


def load_params():
    """Load project configuration."""

    with PARAMS_PATH.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def build_model_pipeline(params):
    """Create an unfitted classification pipeline."""

    model_config = params["model"]

    if model_config["name"] != "logistic_regression":
        raise ValueError("Unsupported model configuration")

    scaler = StandardScaler()

    classifier = LogisticRegression(
        **model_config["classifier"]
    )

    pipeline = Pipeline([
        ("scaler", scaler),
        ("classifier", classifier)
    ])

    return pipeline


def fit_model(X_train, y_train, params):
    """Fit a fresh pipeline using training data only."""

    pipeline = build_model_pipeline(params)

    pipeline.fit(X_train, y_train)

    return pipeline


def save_model_pipeline(pipeline, params):
    """Save the unfitted reference pipeline."""

    output_path = (
        PROJECT_ROOT / params["paths"]["model_artifact"]
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    joblib.dump(pipeline, output_path)


def main():

    params = load_params()

    pipeline = build_model_pipeline(params)

    save_model_pipeline(pipeline, params)

    print("Reference model pipeline created successfully.")


if __name__ == "__main__":
    main()
