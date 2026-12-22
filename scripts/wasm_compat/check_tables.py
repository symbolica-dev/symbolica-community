"""Check a finished Community wheel for bundled reduction and integration tables."""

import argparse
from pathlib import Path
from zipfile import ZipFile

DIST = Path(__file__).resolve().parents[2] / "dist"
QMC_BUDGET = 256 * 1024


def check_tables(wheel):
    schemes = sorted((DIST / "rustred/crates/rustred-core/src/propagator/schemes").glob("*.json"))
    reductions = sorted((DIST / "vakint/crates/vakint/data/rustred").rglob("*.rrbin*"))
    vectors = sorted((DIST / "fastsecdec/crates/fastsecdec-qmc/src/data").glob("*.u64le"))
    if not schemes or not reductions or not vectors:
        raise ValueError("Missing reference tables. Run scripts/wasm_compat/prepare.py first.")
    vector_bytes = sum(path.stat().st_size for path in vectors)
    if vector_bytes > QMC_BUDGET:
        raise ValueError(f"FastSecDec QMC vectors exceed the browser budget ({vector_bytes} bytes)")
    with ZipFile(wheel) as archive:
        modules = [name for name in archive.namelist() if name.endswith(".so")]
        if len(modules) != 1:
            raise ValueError(f"Expected one WebAssembly extension, found {modules}")
        for entry in archive.infolist():
            if ".rrbin" in entry.filename or entry.filename.endswith((".u64le", ".json.gz")):
                raise ValueError(f"Unexpected table in wheel: {entry.filename}")
            if entry.filename.startswith("symbolica/") and entry.filename.endswith(".json") and entry.file_size > QMC_BUDGET:
                raise ValueError(f"Unexpected large JSON in wheel: {entry.filename}")
        module = archive.read(modules[0])
    if not module.startswith(b"\0asm"):
        raise ValueError("Expected an Emscripten wheel")
    for table in schemes + reductions:
        # Look inside the linked module as well as the wheel's ZIP directory.
        # Sample inside each file to avoid shared compression and format headers.
        with table.open("rb") as source:
            source.seek(table.stat().st_size // 2)
            sample = source.read(256)
        if len(sample) >= 64 and sample in module:
            raise ValueError(f"Embedded reduction table: {table.name}")
    print(f"Excluded {len(schemes)} schemes and {len(reductions)} reduction files. "
          f"FastSecDec QMC vectors total {vector_bytes:,} bytes.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheel", type=Path)
    check_tables(parser.parse_args().wheel)
