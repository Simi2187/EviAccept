"""Single entry point for phenotype data under a frozen split."""
from __future__ import annotations

import hashlib
import json
import pathlib
from datetime import datetime, timezone

import pandas as pd


class SealViolation(RuntimeError):
    """Raised when sealed or audit data is requested outside the final audit."""


class SealedDataAccess:
    def __init__(self, phenotypes: pd.DataFrame, id_mapping: pd.DataFrame, frozen_split: dict,
                 audit_log: pathlib.Path, trait: str | None = None):
        self._verify_seal(frozen_split)
        self._split = frozen_split
        self._audit_log = audit_log
        sealed = frozen_split["sealed"]
        # Identifiers are compared as strings: numeric ids (e.g. rice GIDs) are read back from CSV as integers.
        usable = set(id_mapping.loc[id_mapping["status"] == "usable", "material_id"].astype(str))
        phenotypes = phenotypes.assign(material_id=phenotypes["material_id"].astype(str))
        self._sealed_families = set(sealed["families"])
        self._sealed_materials = set(sealed["extra_materials"])
        self._sealed_location = sealed["location"]
        self._audit_year = frozen_split["final_audit"]["year"]
        self._dev_envs = set(frozen_split["development"]["environments"])
        # The seal (families, location, audit year) applies to every trait alike.
        self._trait = trait or frozen_split["target_trait"]
        p = phenotypes[(phenotypes["trait"] == self._trait) & phenotypes["material_id"].isin(usable)]
        self._all = p.dropna(subset=["value"]).copy()

    @staticmethod
    def _verify_seal(split: dict) -> None:
        s = split["sealed"]
        text = "\n".join(s["families"] + [s["location"]] + s["extra_materials"])
        if hashlib.sha256(text.encode()).hexdigest() != s["sha256"]:
            raise SealViolation("frozen split seal digest does not match its contents")

    def _is_sealed(self, frame: pd.DataFrame) -> pd.Series:
        return (frame["group"].isin(self._sealed_families)
                | frame["material_id"].isin(self._sealed_materials)
                | (frame["location"] == self._sealed_location)
                | (frame["year"] == self._audit_year))

    @property
    def sealed_digest(self) -> str:
        return self._split["sealed"]["sha256"]

    def development(self) -> pd.DataFrame:
        """Development records: environment x material means of the requested trait."""
        dev = self._all[self._all["env_id"].isin(self._dev_envs) & ~self._is_sealed(self._all)]
        if self._is_sealed(dev).any():  # defensive: the two filters must agree
            raise SealViolation("development view contains sealed records")
        return self._env_means(dev)

    def development_materials(self) -> list[str]:
        return sorted(self.development()["material_id"].unique())

    def request(self, env_ids: list[str]) -> pd.DataFrame:
        """Development-path request for specific environments; refuses anything sealed."""
        bad = set(env_ids) - self._dev_envs
        if bad:
            raise SealViolation(f"environments outside development: {sorted(bad)}")
        dev = self.development()
        return dev[dev["env_id"].isin(env_ids)]

    def release_audit_labels(self, candidate_id: str, candidate_sha256: str) -> pd.DataFrame:
        """Final audit only: one release per frozen candidate, logged."""
        released = set()
        if self._audit_log.exists():
            for line in self._audit_log.read_text(encoding="utf-8").splitlines():
                released.add(json.loads(line)["candidate_id"])
        if candidate_id in released:
            raise SealViolation(f"candidate {candidate_id} was already audited")
        self._audit_log.parent.mkdir(parents=True, exist_ok=True)
        with self._audit_log.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"candidate_id": candidate_id, "candidate_sha256": candidate_sha256,
                                "released_at": datetime.now(timezone.utc).isoformat()}) + "\n")
        audit = self._all[self._all["year"] == self._audit_year]
        return self._env_means(audit)

    @staticmethod
    def _env_means(frame: pd.DataFrame) -> pd.DataFrame:
        """Average replicated plots of the same material within an environment."""
        return (frame.groupby(["env_id", "location", "year", "material_id", "group"], as_index=False)
                ["value"].mean())
