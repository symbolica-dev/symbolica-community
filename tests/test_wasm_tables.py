"""Guard against shipping reduction data separately or inside the WASM module."""

from zipfile import ZipFile

import pytest

from scripts.wasm_compat import check_tables


@pytest.fixture
def tables(tmp_path, monkeypatch):
    monkeypatch.setattr(check_tables, "DIST", tmp_path)
    for path, payload in (
        ("rustred/crates/rustred-core/src/propagator/schemes/scheme.json", b"a" * 1024),
        ("vakint/crates/vakint/data/rustred/unit.rrbin", b"b" * 1024),
        ("fastsecdec/crates/fastsecdec-qmc/src/data/vector.u64le", b"c" * 128),
    ):
        file = tmp_path / path
        file.parent.mkdir(parents=True)
        file.write_bytes(payload)
    return tmp_path / "test.whl"


def test_small_qmc_vector_is_allowed(tables):
    with ZipFile(tables, "w") as archive:
        archive.writestr("symbolica/core.so", b"\0asm" + b"c" * 128)
    check_tables.check_tables(tables)


@pytest.mark.parametrize("payload", [b"a" * 1024, b"b" * 1024])
def test_rejects_embedded_tables(tables, payload):
    with ZipFile(tables, "w") as archive:
        archive.writestr("symbolica/core.so", b"\0asm" + payload)
    with pytest.raises(ValueError, match="Embedded reduction table"):
        check_tables.check_tables(tables)


def test_rejects_table_file(tables):
    with ZipFile(tables, "w") as archive:
        archive.writestr("symbolica/core.so", b"\0asm")
        archive.writestr("data/artifact.rrbin.gz", b"payload")
    with pytest.raises(ValueError, match="Unexpected table"):
        check_tables.check_tables(tables)
