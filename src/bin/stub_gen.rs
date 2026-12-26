use pyo3_stub_gen::Result;
use symbolica_community::stub_info;

#[path = "stub_gen/compat.rs"]
mod compat;

// FeynKit's stub feature also registers generic Linnet classes in the global
// inventory. The renderer's standalone stub matches the display-only module.
fn graph_stub(package: &str) -> std::io::Result<String> {
    let output = std::process::Command::new("cargo")
        .args(["metadata", "--locked", "--format-version=1"])
        .output()?;
    if !output.status.success() {
        return Err(std::io::Error::other(String::from_utf8_lossy(
            &output.stderr,
        )));
    }
    let metadata: serde_json::Value = serde_json::from_slice(&output.stdout)?;
    let manifest = metadata["packages"]
        .as_array()
        .and_then(|packages| packages.iter().find(|p| p["name"] == package))
        .and_then(|p| p["manifest_path"].as_str())
        .ok_or_else(|| std::io::Error::other(format!("Missing {package} manifest")))?;
    let path = std::path::Path::new(manifest)
        .with_file_name("python/symbolica/community/graph/__init__.pyi");
    std::fs::read_to_string(path)
}

// Keep presentation types shared with the public renderer. Preserve explicit
// aliases such as `Bridges as Bridges` when moving the remaining annotations.
fn diagram_imports(source: &str) -> String {
    let mut result = String::new();
    for line in source.lines() {
        if let Some(names) = line.strip_prefix("from symbolica.community.graph import ") {
            let (public, private): (Vec<_>, Vec<_>) = names
                .split(", ")
                .partition(|name| matches!(*name, "DiagramView" | "RenderSettings"));
            for (suffix, names) in [("", public), ("._linnet", private)] {
                if !names.is_empty() {
                    result.push_str(&format!(
                        "from symbolica.community.graph{suffix} import {}\n",
                        names.join(", ")
                    ));
                }
            }
        } else {
            result.push_str(line);
            result.push('\n');
        }
    }
    result
}

fn main() -> Result<()> {
    let only = match std::env::args().skip(1).collect::<Vec<_>>().as_slice() {
        [] => None,
        [arg] if arg == "--hepkit-only" => Some("hepkit"),
        [arg] if arg == "--fastsecdec-only" || arg == "--sector-decomposition-only" => {
            Some("fastsecdec")
        }
        [arg] if arg == "--tensor-only" || arg == "--spenso-only" => Some("tensor"),
        [arg] if arg == "--oneloop-only" => Some("oneloop"),
        [arg] if arg == "--vakint-only" => Some("vakint"),
        _ => {
            return Err(std::io::Error::other(
                "Usage: stub_gen [--hepkit-only | --sector-decomposition-only | --fastsecdec-only | --tensor-only | --spenso-only | --oneloop-only | --vakint-only]",
            )
            .into());
        }
    };
    let mut stub = stub_info()?;
    if let Some(module) = stub.modules.get_mut("symbolica.community.tensor") {
        spynso3::SpensoModule::prepare_stub_module(module);
    }
    let write_package = |module_name: &str, source: &str| -> std::io::Result<()> {
        let directory = stub.python_root.join(module_name.replace('.', "/"));
        std::fs::create_dir_all(&directory)?;
        let source = compat::python_39_stub_source(source);
        let source = source
            .lines()
            .map(str::trim_end)
            .collect::<Vec<_>>()
            .join("\n");
        std::fs::write(
            directory.join("__init__.pyi"),
            source.trim_end().to_owned() + "\n",
        )
    };
    if only.is_none() || matches!(only, Some("hepkit" | "tensor")) {
        stub.modules
            .remove("symbolica.community.graph")
            .ok_or_else(|| {
                std::io::Error::other("Graph rendering did not register stub metadata")
            })?;
        write_package(
            "symbolica.community.graph",
            &graph_stub("linnet-render-py")?,
        )?;
    }
    if only.is_none() || only == Some("hepkit") {
        let numerical = stub
            .modules
            .remove("symbolica.community.hep.integration")
            .ok_or_else(|| {
                std::io::Error::other("Numerical loop integration did not register stub metadata")
            })?;
        write_package(
            "symbolica.community.hep.integration",
            &format!(
                "{}\nfrom .data import load_higgs_jet_data as load_higgs_jet_data\n",
                numerical
            ),
        )?;
        let integration = stub
            .modules
            .remove("symbolica.community.hepkit.integration")
            .ok_or_else(|| {
                std::io::Error::other("Integration bindings did not register stub metadata")
            })?;
        write_package(
            "symbolica.community.hepkit.integration",
            &format!("{}\n{}\n", integration, hyperbolica::python::STUB_EXTRAS),
        )?;
    }
    if matches!(only, Some("tensor" | "vakint")) {
        let module_name = if only == Some("tensor") {
            "symbolica.community.tensor"
        } else {
            "symbolica.community.hepkit.vakint"
        };
        let module = stub.modules.get(module_name).ok_or_else(|| {
            std::io::Error::other(format!(
                "{module_name} did not register its Python stub inventory"
            ))
        })?;
        let source = if only == Some("tensor") {
            spynso3::SpensoModule::stub_source(module)
        } else {
            module.to_string()
        };
        write_package(module_name, &source)?;
        return Ok(());
    }
    {
        let module = stub
            .modules
            .remove("symbolica.community.hepkit.sector_decomposition")
            .ok_or_else(|| {
                std::io::Error::other(
                    "Sector decomposition did not register its Python stub inventory",
                )
            })?;
        let source = fastsecdec_python::stub_source(&module);
        write_package("symbolica.community.hepkit.sector_decomposition", &source)?;
    }
    if only == Some("fastsecdec") {
        return Ok(());
    }
    let mut reducer = stub
        .modules
        .remove("symbolica.community.hepkit.oneloop")
        .ok_or_else(|| {
            std::io::Error::other("One-loop reducer did not register its Python stub inventory")
        })?;
    // PyO3 synthesizes equality, so it has no Rust method docstring to collect.
    for class in reducer.class.values_mut() {
        if class.name == "MasterIntegral"
            && let Some(methods) = class.methods.get_mut("__eq__")
        {
            for method in methods {
                method.doc = r#"Compare topology and symbolic kinematic arguments.

Examples
--------
>>> from symbolica import S, E
>>> from symbolica.community import hepkit as hep
>>> from symbolica.community.hepkit import oneloop
>>> d, k, p, s = S("d", "k", "p", "s")
>>> kin = hep.Kinematics(d, momenta=[k, p]).with_scalar_product(p, p, s)
>>> family = hep.IntegralFamily([k], [p], [kin.scalar_product(k, k),
...     kin.scalar_product(k-p, k-p)], kinematics=kin)
>>> reduction = oneloop.reduce(family, [1, 1])
>>> coefficient, master = reduction.terms[0]
>>> assert master == reduction.terms[0][1]

Parameters
----------
other : object
    Object to compare with this master. Equality compares the master
    topology and its symbolic kinematic arguments."#;
            }
        }
    }
    let oneloop = format!("{}\n{}", include_str!("../../stubs/oneloop.pyi"), reducer);
    write_package("symbolica.community.hepkit.oneloop", &oneloop)?;
    if only == Some("oneloop") {
        return Ok(());
    }
    // Generation callbacks and reports use Linnet types without exposing
    // generic graph constructors in Community's display-only graph package.
    let linnet = compat::python_39_stub_source(&graph_stub("linnet-py")?);
    std::fs::write(
        stub.python_root
            .join("symbolica/community/graph/_linnet.pyi"),
        linnet,
    )?;
    let mut hepkit = None;
    let mut feynkit = feynkit_py::stub_info()?;
    // Upstream stub generation enables linnet-python. Community shares the
    // graph classes but does not enable the optional diagram conversions.
    if let Some(diagram) = feynkit
        .modules
        .get_mut("symbolica.community.hepkit.diagram")
    {
        for class in diagram.class.values_mut() {
            if class.name == "FeynmanDiagram" {
                class.getter_setters.shift_remove("linnet_selection");
                class.methods.shift_remove("to_graph");
            }
        }
    }
    for file in feynkit_py::stub_files(&feynkit)? {
        // Leave the domain files to FeynKit's renderer, including on a full run.
        stub.modules.remove(&file.module);
        if file.module == "symbolica.community.hepkit" {
            hepkit = Some(file.source);
        } else {
            let source = compat::python_39_stub_source(&file.source);
            let source = match file.module.as_str() {
                "symbolica.community.hepkit.diagram" => diagram_imports(&source),
                // PyO3 returns NotImplemented for other types, as required by
                // object.__eq__. The generated Rust argument is too narrow.
                "symbolica.community.hepkit.kinematics" => source.replace(
                    "def __eq__(self, other: Wavefunction)",
                    "def __eq__(self, other: builtins.object)",
                ),
                _ => source,
            };
            std::fs::write(stub.python_root.join(file.path), source)?;
        }
    }
    let hepkit = hepkit.ok_or_else(|| std::io::Error::other("Missing HEPKit package stub"))?;
    if only != Some("hepkit") {
        if let Some(community) = stub.modules.get_mut("symbolica.community") {
            community.submodules.remove("feynkit");
            community.submodules.remove("spenso");
            community.submodules.remove("vakint");
            community.submodules.insert("tensor".to_owned());
            community.submodules.insert("graph".to_owned());
            community.submodules.insert("hep".to_owned());
        }
        // Keep the shipped canonical Symbolica stub and its community citation API.
        // Binding metadata does not include all of the canonical overloads.
        stub.modules.remove("symbolica.core");
        // These leaf modules are Python packages, so their stubs belong in __init__.pyi.
        let packages = [
            "symbolica.community.tensor",
            "symbolica.community.hepkit.vakint",
        ]
        .into_iter()
        .filter_map(|name| stub.modules.remove(name).map(|module| (name, module)))
        .collect::<Vec<_>>();
        stub.generate()?;
        for (name, module) in packages {
            let source = if name == "symbolica.community.tensor" {
                spynso3::SpensoModule::stub_source(&module)
            } else {
                module.to_string()
            };
            write_package(name, &source)?;
        }
    }
    let source = hepkit
        + "\n"
        + include_str!("../../stubs/ibp.pyi")
        + "\nfrom . import integration as integration\nfrom . import ibp as ibp\nfrom . import rustred as rustred\nfrom . import oneloop as oneloop\nfrom . import sector_decomposition as sector_decomposition\nfrom .sector_decomposition import CompilationSettings as CompilationSettings, StabilitySettings as StabilitySettings, GenerationSession as GenerationSession, IntegrationObservation as IntegrationObservation, SectorContribution as SectorContribution, LiveObservation as LiveObservation, LiveSector as LiveSector, LiveEstimate as LiveEstimate, EvaluatorTiming as EvaluatorTiming\nfrom . import vakint as vakint\n";
    write_package("symbolica.community.hepkit", &source)?;
    Ok(())
}
