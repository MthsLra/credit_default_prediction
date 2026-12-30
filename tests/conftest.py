from pathlib import Path

import pytest
import yaml

from credit.pipeline import build
from credit.splits import load
from credit.synthetic import generate


@pytest.fixture(scope="session")
def config():
    return yaml.safe_load((Path(__file__).parents[1] / "config.yaml").read_text())


@pytest.fixture(scope="session")
def table(tmp_path_factory, config):
    path = tmp_path_factory.mktemp("synthetic")
    generate(path / "raw", range(2000, 2010), loans_per_year=1500)
    return build(path / "raw", path / "work", path / "reports", config)


@pytest.fixture(scope="session")
def data(table, config):
    return load(table, config)
