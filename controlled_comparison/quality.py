"""Closed quality-validator forms used by the matched reference program."""
import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import fmean


@dataclass(frozen=True)
class FiniteRange:
    version: str
    lower: float
    upper: float | None = None

    def __post_init__(self):
        if not math.isfinite(self.lower):
            raise ValueError("The lower bound must be finite.")
        if self.upper is not None and (not math.isfinite(self.upper) or self.upper < self.lower):
            raise ValueError("The upper bound must be finite and at least the lower bound.")


@dataclass(frozen=True)
class DistanceFromPopulationMean:
    version: str
    radius: float

    def __post_init__(self):
        if not math.isfinite(self.radius) or self.radius < 0:
            raise ValueError("The radius must be finite and nonnegative.")


QUALITY = FiniteRange("prediction-qc-v1", 0.0)
INTERPRETER_DIGEST = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def registration(program):
    if type(program) is FiniteRange:
        form, reads, transferable = "finite_range", ["prediction"], True
    elif type(program) is DistanceFromPopulationMean:
        form, reads, transferable = "distance_from_mean", ["prediction", "current_scope_mean"], False
    else:
        raise ValueError("This evaluator does not implement that validator form.")
    description = {"form": form, "parameters": asdict(program), "reads": reads,
                   "row_local": transferable, "interpreter_sha256": INTERPRETER_DIGEST}
    canonical = json.dumps(description, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return {**description, "key": hashlib.sha256(canonical.encode()).hexdigest()}


def evaluate(program, predictions):
    if type(program) is FiniteRange:
        return all(math.isfinite(x) and x >= program.lower
                   and (program.upper is None or x <= program.upper) for x in predictions)
    if type(program) is DistanceFromPopulationMean:
        values = list(predictions)
        if not values or not all(map(math.isfinite, values)):
            return False
        centre = fmean(values)
        return all(abs(x - centre) <= program.radius for x in values)
    raise ValueError("This evaluator does not implement that validator form.")
