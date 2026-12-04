"""Typed dependency graph over contract fields, obligations, tasks, artefacts and evidence."""
from __future__ import annotations

import pathlib

import networkx as nx

from ..contracts.model import Contract

SCOPE_FIELDS = ("crop", "trait", "trait_unit", "population", "environments", "intended_use", "info_cutoff_year")
TASK_INPUTS = {
    "soybean": ("data/raw/soybean_soynam/SoyNAM_all_familes_phenotype_data.tsv.gz",
                "data/raw/soybean_soynam/SoyNAM_parents_and_progeny_4312_SNP_genotypes_Wm82.a2.tsv.gz",
                "data/manifests/soybean/id_mapping.csv"),
    "maize": ("data/raw/maize_g2f/Training_data/1_Training_Trait_Data_2014_2023.csv",
              "data/raw/maize_g2f/Training_data/5_Genotype_Data_All_2014_2025_Hybrids.vcf",
              "data/manifests/maize/id_mapping.csv"),
    "rice": ("data/raw/rice_irri/12284_2023_623_MOESM4_ESM.csv",
             "data/raw/rice_irri/12284_2023_623_MOESM3_ESM.txt",
             "data/manifests/rice/id_mapping.csv"),
}


def task_node(design: str, model: str) -> str:
    return f"task:predict:{design}:{model}"


def build(contract: Contract, tasks: list[tuple[str, str]], run_dir: pathlib.Path | None,
          evidence: list[dict], root: pathlib.Path) -> nx.DiGraph:
    g = nx.DiGraph()
    split = contract.raw["inputs"]["split_manifest"]

    for f in SCOPE_FIELDS:
        g.add_node(f"field:scope.{f}", kind="field")
    for ob in contract.obligations:
        o = f"obligation:{ob.id}"
        g.add_node(o, kind="obligation")
        for f in SCOPE_FIELDS:
            g.add_edge(f"field:scope.{f}", o, kind="conditions")
        for key in ("threshold", "required_design", "model", "metric", "claim_type", "aggregation"):
            fn = f"field:obligations.{ob.id}.{key}"
            g.add_node(fn, kind="field")
            g.add_edge(fn, o, kind="conditions")

    outputs = []
    if run_dir is not None:
        rel = run_dir.resolve().relative_to(root.resolve()).as_posix()
        outputs = [f"artefact:{rel}/predictions.csv", f"artefact:{rel}/run_record.json"]
    for design, model in tasks:
        t = task_node(design, model)
        g.add_node(t, kind="task", design=design, model=model)
        for a in (*TASK_INPUTS[contract.scope["crop"]], split):
            g.add_edge(f"artefact:{a}", t, kind="computes")
        for f in ("crop", "trait"):  # a prediction task computes one trait of one crop
            g.add_edge(f"field:scope.{f}", t, kind="computes")
        for out in outputs:
            g.add_edge(t, out, kind="computes")

    for e in evidence:
        en = f"evidence:{e['evidence_id']}"
        g.add_node(en, kind="evidence", validator=e["producer"]["validator"])
        for rel_path in e["inputs"]:
            g.add_edge(f"artefact:{rel_path}", en, kind="reads")
        for ob in contract.obligations:
            if ob.validator == e["producer"]["validator"] and ob.evidence_type == e["evidence_type"]:
                g.add_edge(en, f"obligation:{ob.id}", kind="supports")
    for n, data in g.nodes(data=True):
        data.setdefault("kind", n.split(":", 1)[0])
    return g


def changed_nodes(changes: list[dict], source: Contract, target: Contract, root: pathlib.Path,
                  base_run: pathlib.Path | None = None) -> set[str]:
    """Semantic change set: changed contract fields plus input artefacts whose content changed.

    Amendment 3: task inputs changed in place (a corrected phenotype file, new genotypes, a revised
    identifier mapping) are detected by comparing their current digests with those recorded next to the
    prediction artefact (`input_digests.json`); an artefact without that record contributes nothing."""
    nodes = set()
    record = base_run / "input_digests.json" if base_run is not None else None
    if record is not None and record.exists():
        import hashlib
        import json
        for rel, digest in json.loads(record.read_text(encoding="utf-8")).items():
            path = root / rel
            if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                nodes.add(f"artefact:{rel}")
    for c in changes:
        path = c["path"]
        if path.startswith("scope.") or path.startswith("obligations."):
            parts = path.split(".")
            nodes.add("field:" + ".".join(parts[:3] if parts[0] == "obligations" else parts[:2]))
            if parts[0] == "obligations" and len(parts) == 2:  # whole obligation added or removed
                nodes.add(f"obligation:{parts[1]}")
    for name, rel in target.raw["inputs"].items():
        if source.raw["inputs"].get(name) != rel:
            old = source.raw["inputs"].get(name)
            # a re-pointed input is a change only if the content differs
            if old is None or not (root / old).exists() or \
                    (root / old).read_bytes() != (root / rel).read_bytes():
                nodes.add(f"artefact:{rel}")
                if old:
                    nodes.add(f"artefact:{old}")
    return nodes


def affected(g_old: nx.DiGraph, g_new: nx.DiGraph, changed: set[str]) -> set[str]:
    """Forward closure of the change set over the union of the old and the candidate graph."""
    union = nx.compose(g_old, g_new)
    closure = set()
    for n in changed:
        if n in union:
            closure |= {n} | nx.descendants(union, n)
    return closure
