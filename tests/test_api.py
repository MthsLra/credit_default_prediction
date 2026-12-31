import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from credit.api import Loan, create_app
from credit.gbm import Gbm
from credit.registry import load_approved, register
from credit.splits import load, time_split

LOAN = Loan.model_config["json_schema_extra"]["example"] | {"mi_pct": 25}


@pytest.fixture(scope="module")
def serving(config):
    return {**config, "splits": {**config["splits"], "holdout_from": 2008}}


@pytest.fixture(scope="module")
def folder(table, serving, tmp_path_factory):
    path = tmp_path_factory.mktemp("registry")
    assert register(table, serving, approve=True, folder=path) == "1"
    assert register(table, serving, approve=False, folder=path) == "2"
    return path


@pytest.fixture
def client(folder, serving, tmp_path):
    with TestClient(create_app(serving, folder, tmp_path / "log.jsonl")) as c:
        c.log = tmp_path / "log.jsonl"
        yield c


def test_only_the_approved_version_is_served(client):
    health = client.get("/health").json()
    assert health["status"] == "ok" and health["model_version"] == "1"


def test_api_matches_the_offline_model(client, table, serving, config):
    train, _ = time_split(load(table, serving), 2008)
    offline = Gbm(serving).fit(train)
    test = time_split(load(table, config), 2008)[1]
    expected = offline.predict(test)
    for i in range(0, len(test), len(test) // 25):
        body = {}
        for name in config["features"]:
            value = test[name][i]
            if name in config["scorecard"]["numeric"]:
                body[name] = None if np.isnan(value) else float(value)
            elif name in ("multiple_borrowers", "first_time_buyer", "relief_refinance"):
                body[name] = None if value == "missing" else value == "1"
            else:
                body[name] = None if value == "missing" else str(value)
        answer = client.post("/score", json=body)
        assert answer.status_code == 200, answer.text
        assert answer.json()["default_probability"] == pytest.approx(expected[i], abs=1e-12)


def test_reasons_are_sorted_and_raise_risk(client):
    pushes = [r["push"] for r in client.post("/score", json=LOAN).json()["main_reasons"]]
    assert 1 <= len(pushes) <= 3
    assert pushes == sorted(pushes, reverse=True) and min(pushes) > 0


@pytest.mark.parametrize("change", [
    {"credit_score": 900}, {"credit_score": "high"}, {"dti": -1}, {"purpose": "X"},
    {"orig_upb": None}, {"orig_upb": 0}, {"cltv": 80}, {"interest_rate": 5}, {"ltv": "NaN"},
])
def test_bad_input_is_refused_and_not_logged(client, change):
    assert client.post("/score", json={**LOAN, **change}).status_code == 422
    assert not client.log.exists()


def test_missing_field_is_refused(client):
    assert client.post("/score", json={k: v for k, v in LOAN.items() if k != "dti"}
                       ).status_code == 422


def test_unusual_values_are_flagged(client):
    assert client.post("/score", json=LOAN).json()["outside_training_range"] == []
    odd = client.post("/score", json={**LOAN, "ltv": 180, "cltv": 180}).json()
    assert odd["outside_training_range"] == ["ltv", "cltv"]


def test_every_decision_is_logged_without_raw_inputs(client):
    answers = [client.post("/score", json=x).json() for x in (LOAN, LOAN, {**LOAN, "dti": 20})]
    lines = [json.loads(line) for line in client.log.read_text().splitlines()]
    assert [x["request_id"] for x in lines] == [a["request_id"] for a in answers]
    assert lines[0]["input_sha256"] == lines[1]["input_sha256"] != lines[2]["input_sha256"]
    assert lines[0]["model_version"] == "1" and lines[0]["time"].endswith("+00:00")
    assert not set(LOAN) & set(lines[0])


def test_no_score_without_a_log(client):
    client.log.mkdir()  # makes the log impossible to write
    answer = client.post("/score", json=LOAN)
    assert answer.status_code == 503 and "default_probability" not in answer.text


def test_restored_model_keeps_its_facts(folder, serving):
    model, facts = load_approved(serving, folder)
    assert facts["outcomes_known_before"] == "2008-01" and len(facts["table_sha256"]) == 64
    assert model.features == Gbm(serving).features
    shuffled = {**facts, "numeric": dict(sorted(facts["numeric"].items(), reverse=True))}
    assert list(Gbm.restore(model.model, shuffled).numeric) == list(Gbm(serving).numeric)
    with pytest.raises(ValueError, match="do not match"):
        Gbm.restore(model.model, {**facts, "numeric": {"credit_score": -1}})
