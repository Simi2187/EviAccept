"""SHA-256 over the crop-agnostic core (every .py file under breeding_cc/ except the crop adapters)."""
import hashlib
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
ADAPTERS = {"soybean.py", "maize.py", "rice.py"}


def core_files() -> list[pathlib.Path]:
    return sorted(p for p in (ROOT / "breeding_cc").rglob("*.py")
                  if not (p.parent.name == "data_manifests" and p.name in ADAPTERS))


def core_hash() -> str:
    h = hashlib.sha256()
    for p in core_files():
        h.update(p.relative_to(ROOT).as_posix().encode())
        h.update(p.read_bytes())
    return h.hexdigest()


if __name__ == "__main__":
    print(len(core_files()), "core files; sha256", core_hash())
