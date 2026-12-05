"""Read-only access to the models the live engine already trained (`<data dir>/models/current.json`), for lab services.

The lab never trains, changes or writes them: this reads the JSON the engine saved and evaluates the saved weights as they
are (`learners.Logistic`, `Calibrated` and `TechnicalRule` predictions, written out here because `learners` reaches the news
fetchers the lab may not import), without importing the engine, the store or `training`. Kinds the lab does not evaluate (the
nearest-neighbour and news models) load as `Unsupported` and fail only if a service uses one.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field

from ..strategy import rule_score


def _sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))


def _logit(p: float) -> float:
    p = min(max(p, 1e-4), 1 - 1e-4)
    return math.log(p / (1 - p))


class Logistic:
    def __init__(self, d: dict):
        self.d = d

    def predict(self, x) -> float:
        d = self.d
        z = [max(-5.0, min(5.0, (v - m) / s)) for v, m, s in zip(x, d["mean"], d["scale"])]
        return _sigmoid(d["bias"] + sum(w * v for w, v in zip(d["weights"], z)))


class Calibrated:
    def __init__(self, inner, platt):
        self.inner, self.platt = inner, platt

    def predict(self, x) -> float:
        p = self.inner.predict(x)
        return self.platt.predict([_logit(p)]) if self.platt else p


class Technical:
    def predict(self, x) -> float:
        return 0.5 + 0.5 * rule_score(x)


class Unsupported:
    def __init__(self, kind: str):
        self.kind = kind

    def predict(self, x) -> float:
        raise ValueError(f"the lab does not evaluate saved {self.kind} models")


def build(d: dict):
    kind = d["kind"]
    if kind == "logistic":
        return Logistic(d)
    if kind == "calibrated":
        return Calibrated(build(d["inner"]), Logistic(d["platt"]) if d["platt"] else None)
    if kind == "technical":
        return Technical()
    return Unsupported(kind)


@dataclass
class Saved:
    name: str
    model: object
    weight: float
    metrics: dict
    group: str
    details: dict = field(default_factory=dict)


@dataclass
class SavedModels:
    models: dict[str, Saved] = field(default_factory=dict)
    trained_at: str = ""


def load(directory: str) -> SavedModels | None:
    path = os.path.join(directory, "models", "current.json")
    if not os.path.exists(path):
        return None
    with open(path) as fh:
        d = json.load(fh)
    return SavedModels({n: Saved(n, build(m["model"]), m["weight"], m["metrics"], m["group"], m.get("details", {}))
                        for n, m in d["models"].items()}, d.get("trained_at", ""))
