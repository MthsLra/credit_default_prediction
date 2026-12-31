"""Train the model to be served and register it: python -m credit.registry --approve

It learns from every loan whose outcome was known before the final holdout begins, so it is
the same model the final test will judge.
"""

import argparse
import hashlib
import os
from importlib import import_module
from pathlib import Path

import yaml

from credit.gbm import Gbm
from credit.pipeline import ROOT
from credit.splits import load, time_split


def connect(experiment: str | None = None, folder: Path = ROOT):
    """MLflow with everything stored on this machine and nothing sent elsewhere."""
    os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    import mlflow

    mlflow.set_tracking_uri(f"sqlite:///{folder / 'mlflow.db'}")
    if experiment:
        if mlflow.get_experiment_by_name(experiment) is None:
            mlflow.create_experiment(experiment, (folder / "mlruns" / experiment).as_uri())
        mlflow.set_experiment(experiment)
    return mlflow


def register(table: Path, config: dict, approve: bool, folder: Path = ROOT) -> str:
    """Returns the new version number."""
    train, _ = time_split(load(table, config), config["splits"]["holdout_from"])
    model = Gbm(config).fit(train)
    metadata = model.to_metadata(train) | {
        "training_loans": len(train),
        "training_defaults": int(train["defaulted"].sum()),
        "outcomes_known_before": f"{config['splits']['holdout_from']}-01",
        "table_sha256": hashlib.sha256(table.read_bytes()).hexdigest(),
    }
    mlflow = connect("serving", folder)
    flavor = import_module("mlflow.lightgbm")
    name = config["serving"]["model_name"]
    with mlflow.start_run(run_name=name):
        mlflow.log_params(model.chosen)
        mlflow.log_dict(config, "config.yaml")
        info = flavor.log_model(
            model.model, name="model", registered_model_name=name, metadata=metadata
        )
    version = str(info.registered_model_version)
    if approve:
        mlflow.MlflowClient().set_registered_model_alias(
            name, config["serving"]["approved_alias"], version
        )
    return version


def load_approved(config: dict, folder: Path = ROOT) -> tuple[Gbm, dict]:
    """The approved model and its facts, including name and version."""
    mlflow = connect(folder=folder)
    flavor = import_module("mlflow.lightgbm")
    name, alias = config["serving"]["model_name"], config["serving"]["approved_alias"]
    version = mlflow.MlflowClient().get_model_version_by_alias(name, alias).version
    uri = f"models:/{name}/{version}"  # pinned, so the label cannot move between the two reads
    metadata = mlflow.models.get_model_info(uri).metadata
    model = Gbm.restore(flavor.load_model(uri), metadata)
    return model, metadata | {"name": name, "version": str(version)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", type=Path, default=ROOT / "data/model_table.parquet")
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    parser.add_argument("--approve", action="store_true", help="let the API serve this version")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    version = register(args.table, config, args.approve)
    status = "approved for serving" if args.approve else "not approved yet"
    print(f"Registered {config['serving']['model_name']} version {version}, {status}")


if __name__ == "__main__":
    main()
