"""Scoring service: uvicorn --factory credit.api:create_app --host 127.0.0.1

It has no login, so keep it on this machine or behind something that does.
"""

import hashlib
import json
import os
import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import yaml
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, model_validator

from credit.explain import reason_pushes
from credit.pipeline import ROOT
from credit.registry import load_approved
from credit.splits import Data


class Loan(BaseModel):
    """Facts known when the loan is made. Use null when a value is unknown."""

    model_config = ConfigDict(extra="forbid", json_schema_extra={"example": {
        "credit_score": 645, "ltv": 95, "cltv": 95, "dti": 46, "mi_pct": 30, "orig_upb": 250000,
        "term_months": 360, "units": 1, "multiple_borrowers": False, "first_time_buyer": True,
        "occupancy": "P", "purpose": "P", "channel": "R", "property_type": "SF",
        "relief_refinance": False,
    }})

    credit_score: float | None = Field(ge=300, le=850)
    ltv: float | None = Field(ge=1, le=998, description="Loan-to-value ratio, %")
    cltv: float | None = Field(ge=1, le=998, description="Loan-to-value with all loans, %")
    dti: float | None = Field(ge=0, le=65, description="Monthly debts / monthly income, %")
    mi_pct: float | None = Field(ge=0, le=55, description="Mortgage insurance cover, %")
    orig_upb: float = Field(gt=0, le=1e8, description="Amount borrowed, US$")
    term_months: float = Field(ge=1, le=600)
    units: float | None = Field(ge=1, le=4)
    multiple_borrowers: bool | None
    first_time_buyer: bool | None
    occupancy: Literal["P", "I", "S"] | None = Field(description="Primary, investment, second home")
    purpose: Literal["P", "C", "N", "R"] | None = Field(
        description="Purchase, cash-out refinance, no-cash-out refinance, other refinance")
    channel: Literal["R", "B", "C", "T"] | None = Field(
        description="Retail, broker, correspondent, unspecified third party")
    property_type: Literal["CP", "CO", "PU", "SF", "MH"] | None = Field(
        description="Co-op, condo, planned unit development, single-family, manufactured")
    relief_refinance: bool = False

    @model_validator(mode="after")
    def combined_ltv_includes_this_loan(self):
        if self.ltv is not None and self.cltv is not None and self.cltv < self.ltv:
            raise ValueError("cltv covers all loans on the property, so it cannot be below ltv")
        return self


class Reason(BaseModel):
    reason: str
    push: float = Field(description="Added to the log-odds of default")


class Score(BaseModel):
    request_id: str
    default_probability: float = Field(description="Chance of being 90+ days late in 24 months")
    main_reasons: list[Reason] = Field(description="What raises the risk most, largest first")
    outside_training_range: list[str] = Field(
        description="Inputs beyond anything seen in training, where the score is less reliable")
    model_name: str
    model_version: str


def to_data(loan: Loan, numeric: dict) -> Data:
    columns = {}
    for name, value in loan.model_dump().items():
        if name in numeric:
            columns[name] = np.array([np.nan if value is None else value], dtype=float)
        else:
            # Yes/no facts are stored as "1" and "0" in the training table.
            text = str(int(value)) if isinstance(value, bool) else value
            columns[name] = np.array(["missing" if text is None else text])
    return Data(columns)


class DecisionLog:
    """One JSON line per decision. Inputs are stored as a hash, not in full."""

    def __init__(self, path: Path):
        self.path, self.lock = path, threading.Lock()
        path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, entry: dict) -> None:
        with self.lock, self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, sort_keys=True) + "\n")
            f.flush()
            os.fsync(f.fileno())


def create_app(config: dict | None = None, folder: Path = ROOT, log: Path | None = None) -> FastAPI:
    config = config or yaml.safe_load((ROOT / "config.yaml").read_text())
    model, facts = load_approved(config, folder)
    decisions = DecisionLog(log or folder / "data" / "decisions.jsonl")
    app = FastAPI(title="Mortgage default scoring", version=facts["version"])

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "model_name": facts["name"], "model_version": facts["version"],
                "outcomes_known_before": facts["outcomes_known_before"],
                "training_loans": facts["training_loans"]}

    @app.post("/score")
    def score(loan: Loan) -> Score:
        data = to_data(loan, model.numeric)
        pushes = model.contributions(data)
        frame = pd.DataFrame({f"push_lightgbm_{f}": v for f, v in pushes.items()})
        ranked = reason_pushes(frame, "lightgbm").iloc[0].sort_values(ascending=False)
        ranges = facts["training_range"]
        outside = [f for f in model.numeric if not np.isnan(data[f][0])
                   and not ranges[f][0] <= data[f][0] <= ranges[f][1]]
        result = Score(
            request_id=str(uuid.uuid4()), default_probability=float(model.predict(data)[0]),
            main_reasons=[Reason(reason=r, push=round(float(v), 4))
                          for r, v in ranked.head(3).items() if v > 0],
            outside_training_range=outside, model_name=facts["name"],
            model_version=facts["version"],
        )
        canonical = json.dumps(loan.model_dump(), sort_keys=True).encode()
        try:
            decisions.write({"time": datetime.now(UTC).isoformat(),
                             "input_sha256": hashlib.sha256(canonical).hexdigest(),
                             **result.model_dump()})
        except OSError as error:
            # An unrecorded decision must not be used.
            raise HTTPException(503, "The decision could not be logged, so no score") from error
        return result

    return app
