"""Intent confirmation: show the requester what an approved candidate changes before it is activated."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone

from ..contracts.model import Contract
from .changes import diff


def render(source: Contract, target: Contract) -> list[str]:
    items = []
    for c in diff(source, target):
        if c.path == "goal_revision":
            continue
        if c.path == "description":
            items.append("description reworded")
        elif c.path in ("scope.environments", "scope.population"):
            before, after = set(c.before), set(c.after)
            what = c.path.split(".")[1]
            items.append(f"{what}: {len(before)} -> {len(after)}; added {sorted(after - before) or 'none'}; "
                         f"removed {sorted(before - after) or 'none'}")
        elif c.path.startswith("obligations.") and c.before is None:
            items.append(f"new obligation {c.obligation_id}")
        elif c.path.startswith("obligations.") and c.after is None:
            items.append(f"obligation {c.obligation_id} removed")
        else:
            items.append(f"{c.path}: {c.before!r} -> {c.after!r}")
    return items or ["no semantic change"]


@dataclass
class Confirmation:
    migration_id: str
    items: list[str]
    confirmed: bool
    confirmed_by: str
    note: str = ""
    time: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def confirm(migration: dict, source: Contract, target: Contract, decide_fn, who: str) -> Confirmation:
    """decide_fn(items) -> (bool, note). In deployment this is the human requester; in experiments a
    recorded stand-in, reported as such."""
    items = render(source, target)
    ok, note = decide_fn(items)
    return Confirmation(migration["migration_id"], items, bool(ok), who, note,
                        datetime.now(timezone.utc).isoformat())
