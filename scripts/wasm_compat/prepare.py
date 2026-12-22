"""Stage pinned upstream sources with the compatibility patches for this local build."""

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

# Only the independent Vakint package is patched from GammaLoop. All FeynKit
# crates, including those used by Vakint, resolve through Cargo's main pin.
PACKAGES = {
    "rustred": {
        "rustred-feynkit": "crates/rustred-feynkit",
        "rustred": "crates/rustred-core",
        "rustred-app": "crates/rustred-app",
        "rustred-resources": "crates/rustred-resources",
    },
    "fastsecdec": {"fastsecdec-python": "bindings/python"},
    "rustflow": {"symbolica-amflow": ""},
    "hyperbolica": {"hyperbolica": ""},
    "one-loop-reduce": {"one-loop-reduce-python": "crates/one-loop-reduce-python"},
    "vakint": {"vakint": "crates/vakint"},
}
RUSTRED = "898609a594170857f23052eca4d3afb7025e147f"


def stage(name, packages):
    dep = DEPS[next(iter(packages))]
    rev = RUSTRED if name == "rustred" else dep["rev"]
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
            paths = ["Cargo.toml", "crates/vakint"] if name == "vakint" else ["."]
            subprocess.run(["git", "checkout", rev, "--", *paths], cwd=repo, check=True)
            subprocess.run(["git", "apply", "--unidiff-zero", patch], cwd=repo, check=True)
            (repo / ".git").rename(Path(temp) / "git")
            (repo / ".community-source.json").write_text(json.dumps(stamp) + "\n")
            repo.rename(output)
    lines = [f'[patch."{dep["git"]}"]']
    for package, suffix in packages.items():
        path = (output / suffix).relative_to(ROOT)
        lines.append(f'{package} = {{ path = "{path}" }}')
    return "\n".join(lines)


def main():
    DIST.mkdir(exist_ok=True)
    blocks = [stage(name, packages) for name, packages in PACKAGES.items()]
    config = ROOT / ".cargo/wasm-compat.toml"
    contents = "\n\n".join(blocks) + "\n"
    if config.exists() and config.read_text() != contents:
        raise SystemExit(f"Move the existing {config} aside before replacing it.")
    if not config.exists():
        config.write_text(contents)
    metadata = json.loads(subprocess.check_output(
        ["cargo", "metadata", "--locked", "--format-version=1"], cwd=ROOT
    ))
    for name, packages in PACKAGES.items():
        for package, suffix in packages.items():
            resolved = [Path(p["manifest_path"]) for p in metadata["packages"] if p["name"] == package]
            if resolved != [DIST / name / suffix / "Cargo.toml"]:
                raise SystemExit(f"Expected one staged {package}, found {resolved}")


if __name__ == "__main__":
    main()
