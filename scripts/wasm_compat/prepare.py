"""Stage the pinned Vakint source and optional FastSecDec browser tests."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DIST = ROOT / "dist"
MANIFEST = tomllib.loads((ROOT / "Cargo.toml").read_text())
DEPS = MANIFEST["dependencies"] | MANIFEST["target"]['cfg(not(target_arch = "wasm32"))']["dependencies"]


def stage(name, dep, paths):
    rev = dep["rev"]
    patch = HERE / f"{name}.patch"
    output = DIST / name
    stamp = {
        "git": dep["git"],
        "rev": rev,
        "patch_sha256": hashlib.sha256(patch.read_bytes()).hexdigest(),
    }
    if output.exists():
        marker = output / ".community-source.json"
        if not marker.is_file() or json.loads(marker.read_text()) != stamp:
            raise SystemExit(f"Existing source tree differs. Move {output} aside before rebuilding.")
    else:
        with tempfile.TemporaryDirectory(dir=DIST) as temp:
            repo = Path(temp) / "repo"
            subprocess.run(["git", "init", "-q", repo], check=True)
            subprocess.run(["git", "fetch", "--depth=1", "--no-tags", dep["git"], rev], cwd=repo, check=True)
            subprocess.run(["git", "checkout", rev, "--", *paths], cwd=repo, check=True)
            subprocess.run(["git", "apply", "--unidiff-zero", patch], cwd=repo, check=True)
            (repo / ".git").rename(Path(temp) / "git")
            (repo / ".community-source.json").write_text(json.dumps(stamp) + "\n")
            repo.rename(output)
    return output


def main(*, fastsecdec_tests=False):
    DIST.mkdir(exist_ok=True)
    # Vakint keeps its independent revision while its companion crates use
    # GammaLoop main. All other Rust dependencies resolve directly in Cargo.
    vakint = DEPS["vakint"]
    checkout = stage("vakint", vakint, ["Cargo.toml", "crates/vakint"])
    config = ROOT / ".cargo/wasm-compat.toml"
    contents = (
        f'[patch."{vakint["git"]}"]\n'
        'vakint = { path = "dist/vakint/crates/vakint" }\n'
    )
    if config.exists() and config.read_text() != contents:
        raise SystemExit(f"Move the existing {config} aside before replacing it.")
    if not config.exists():
        config.write_text(contents)
    metadata = json.loads(subprocess.check_output(
        ["cargo", "metadata", "--locked", "--format-version=1"], cwd=ROOT
    ))
    resolved = [Path(p["manifest_path"]) for p in metadata["packages"] if p["name"] == "vakint"]
    if resolved != [checkout / "crates/vakint/Cargo.toml"]:
        raise SystemExit(f"Expected one staged vakint, found {resolved}")
    if fastsecdec_tests:
        stage("fastsecdec", DEPS["fastsecdec-python"], ["bindings/python", "examples/hepkit"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fastsecdec-tests", action="store_true",
                        help="Stage the patched Pyodide test runner separately from Cargo")
    args = parser.parse_args()
    main(fastsecdec_tests=args.fastsecdec_tests)
