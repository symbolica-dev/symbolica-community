"""Exercise the HEP domain API against the host's Symbolica kernel."""

import ast
import importlib
import os
import subprocess
import sys
import threading
from pathlib import Path

import pytest
from symbolica import E, Expression, S
from symbolica.community import graph
from symbolica.community import hepkit as hep
from symbolica.community.tensor import Representation, TensorExpression, TensorName, dot

MODEL_PATH = Path(__file__).parents[1] / "examples/hep/scalar_phi3.json"


@pytest.fixture
def model():
    return hep.Model(str(MODEL_PATH))


def test_domain_namespaces_and_stubs():
    assert hep.__name__ == "symbolica.community.hepkit"
    assert importlib.import_module("symbolica.community.hepkit") is hep
    for domain in (
        "model", "ufo", "diagram", "amplitude", "kinematics",
        "observables", "energy", "integrals", "tensor",
    ):
        module = importlib.import_module(f"{hep.__name__}.{domain}")
        assert module is getattr(hep, domain)
        path = Path(hep.__file__).with_name(f"{domain}.pyi")
        tree = ast.parse(path.read_text(), feature_version=9)
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and not node.name.startswith("_"):
                cls = getattr(module, node.name)
                assert cls.__module__ == module.__name__
                for method in node.body:
                    if isinstance(method, ast.FunctionDef):
                        assert hasattr(cls, method.name), (node.name, method.name)
    for name in ("Bridges", "Classes"):
        assert getattr(hep.diagram, name).__module__ == graph.__name__
    for name in ("Run", "GenerationProgress", "Particle", "CffRepresentation",
                 "Wavefunction", "ThreeMomentum", "JetDefinition", "DiagramEdge"):
        assert not hasattr(hep, name)
    assert not hasattr(hep, "initialize_module")
    assert not hasattr(hep, "GenerationOptions")
    classes = {
        name: value for name, value in vars(hep).items() if isinstance(value, type)
    }
    for name in ("DiagramRender", "LayoutSettings", "Stroke", "RenderSettings"):
        assert getattr(graph, name).__module__ == "symbolica.community.graph"
    sector_shared = {
        "CompilationSettings", "StabilitySettings", "GenerationSession",
        "IntegrationObservation", "SectorContribution", "LiveObservation",
        "LiveSector", "LiveEstimate", "EvaluatorTiming",
    }
    for name in sector_shared:
        assert classes.pop(name) is getattr(hep.sector_decomposition, name)
        assert getattr(hep, name).__module__ == "symbolica.community.hepkit.sector_decomposition"
    for domain, names in {
        "model": ["Model"], "ufo": ["UfoLoader"],
        "diagram": ["FeynmanDiagram", "Process"],
        "amplitude": ["Amplitude", "SquaredAmplitude"],
        "kinematics": ["FourMomentum", "Kinematics"],
        "integrals": ["IntegralFamily"], "tensor": ["TensorReducer"],
    }.items():
        for name in names:
            assert classes.pop(name) is getattr(getattr(hep, domain), name)
    assert all(value.__module__ == hep.__name__ for value in classes.values())
    stub = Path(hep.__file__).with_name("__init__.pyi").read_text()
    stub_ast = ast.parse(stub, feature_version=9)
    declarations = {
        node.name for node in stub_ast.body if isinstance(node, ast.ClassDef)
    }
    assert classes.keys() <= declarations
    reexports = {
        alias.name
        for node in stub_ast.body
        if isinstance(node, ast.ImportFrom)
        and node.level == 1 and node.module == "sector_decomposition"
        for alias in node.names
        if alias.name == alias.asname
    }
    assert sector_shared <= reexports
    assert "symbolica.community.feynkit" not in stub


def test_reusable_requests_share_the_public_domain_types():
    from symbolica.community.hepkit.diagram import (
        AmplitudeRequest, Bridges, CrossSectionRequest, Process, TopologyRules,
    )

    process = hep.Model.phi3().process(["phi"], ["phi", "phi"])
    assert isinstance(process, Process)
    rules = TopologyRules.amputated(bridges=Bridges.at_most(0))
    request = process.amplitude_request(loops=1, topology=rules)
    assert isinstance(request, AmplitudeRequest)
    assert isinstance(request.process, hep.Process)
    assert isinstance(process.cross_section_request(loops=1), CrossSectionRequest)
    assert not hasattr(hep.FeynmanDiagram, "linnet_selection")
    assert not hasattr(hep.FeynmanDiagram, "to_graph")


@pytest.mark.parametrize("module_name", ["symbolica.hep", "symbolica.hepkit"])
def test_superseded_hep_import_is_removed(module_name):
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module(module_name)


def test_numerical_integration_namespace_preserves_existing_integrator():
    numerical = importlib.import_module("symbolica.community.hep.integration")
    definite = importlib.import_module("symbolica.community.hepkit.integration")
    assert numerical is not definite
    assert (
        numerical.IntegralEvaluator.__module__ == "symbolica.community.hep.integration"
    )
    assert definite.integrate.__module__ == "symbolica.community.hepkit.integration"
    assert importlib.import_module("symbolica.community.hepkit") is hep


@pytest.mark.skipif(not hasattr(hep, "IBPFamily"), reason="IBP is native-only")
def test_ibp_package_reuses_flat_class_identities():
    ibp = importlib.import_module("symbolica.community.hepkit.ibp")
    assert ibp.__name__ == "symbolica.community.hepkit.ibp"
    assert ibp.__path__
    assert ibp.__spec__.submodule_search_locations is not None
    for name in ("IBPFamily", "IBPRule", "IBPSolution"):
        assert getattr(ibp, name) is getattr(hep, name)
        assert getattr(ibp, name).__module__ == "symbolica.community.hepkit"


def test_generate_diagram_and_cff(model):
    process = model.process(["scalar_0"], ["scalar_0", "scalar_0"])
    generated = process.generate_diagrams(
        loops=1, max_vertices=3, self_loops=False
    )
    assert generated.report.completed
    assert len(generated.diagrams) > 0
    diagram = generated.diagrams[0]
    assert isinstance(diagram, hep.FeynmanDiagram)
    assert diagram.loop_count == 1
    denominator = diagram.denominator_expression()
    assert isinstance(denominator, TensorExpression)
    assert denominator.is_scalar
    assert diagram.superficial_degree_of_divergence() == -2
    assert diagram.superficial_degree_of_divergence(dimension=6) == 0
    diagram.validate()
    restored = hep.FeynmanDiagram.from_json(model, diagram.to_json())
    from_dot = hep.FeynmanDiagram.from_dot(model, diagram.to_dot())
    assert restored.loop_count == from_dot.loop_count == 1
    assert restored.name == diagram.name
    assert len(restored.loop_momentum_bases()[0].loop_edges) == 1
    cff = restored.integrate_energy(method="cff")
    assert isinstance(cff, hep.energy.CffRepresentation)
    assert len(cff) > 0
    assert isinstance(cff.to_expression(), Expression)
    assert diagram.integrate_energy(method="cff").to_expression() == cff.to_expression()


def test_generation_keywords_and_empty_results(model):
    incoming, outgoing = ["scalar_0"], ["scalar_0", "scalar_0"]
    process = model.process(incoming, outgoing)
    kwargs = {"loops": 0, "max_vertices": 3, "orders": {"QCD": 1}}
    generated = process.generate_diagrams(**kwargs)
    ranged = model.process(incoming, outgoing).generate_diagrams(
        loops=0, max_vertices=3, orders={"QCD": (1, 1)},
    )
    assert len(generated.diagrams) > 0
    assert [diagram.id for diagram in generated.diagrams] == [
        diagram.id for diagram in ranged.diagrams
    ]
    assert kwargs["orders"] == {"QCD": 1}
    for result in (
        model.process(incoming, outgoing).generate_diagrams(
            exclude_particles=["scalar_0"], **kwargs
        ),
        process.generate_diagrams(loops=0, max_vertices=3, orders={"QCD": 0}),
    ):
        assert result.report.completed
        assert len(result.diagrams) == 0
        assert result.diagrams == []


@pytest.mark.parametrize("threads", [1, 2])
def test_generation_progress_on_calling_thread(model, threads):
    events = []
    caller = threading.get_ident()
    process = model.process(["scalar_0"], ["scalar_0", "scalar_0"])

    def report(progress):
        assert threading.get_ident() == caller
        assert isinstance(progress, hep.diagram.GenerationProgress)
        assert progress.completed >= 0
        assert progress.total is None or progress.total >= progress.completed
        events.append(progress)

    def generate(callback):
        return process.generate_diagrams(
            loops=1, max_vertices=3, run=hep.diagram.Run(threads=threads, progress=callback)
        )

    result = generate(report)
    assert result.report.completed and len(result.diagrams) > 0
    assert events and events[-1].stage == hep.diagram.Stage.Done

    def fail(progress):
        raise RuntimeError("progress callback failed")

    with pytest.raises(RuntimeError, match="progress callback failed"):
        generate(fail)
    assert generate(report).report.completed


@pytest.mark.skipif(os.name != "posix", reason="Uses POSIX SIGINT delivery")
@pytest.mark.parametrize("threads", [1, 2])
def test_generation_keyboard_interrupt_and_recovery(threads):
    # Isolate the native call so a missing signal hook cannot hang pytest.
    script = r"""
import os
import signal
import sys
import threading
from symbolica.community import hepkit as hep

model = hep.Model(sys.argv[1])
process = model.process(["scalar_0"], ["scalar_0", "scalar_0"])
timer = threading.Timer(0.2, lambda: os.kill(os.getpid(), signal.SIGINT))
timer.daemon = True
timer.start()
try:
    process.generate_diagrams(loops=6, threads=int(sys.argv[2]), max_vertices=13)
except KeyboardInterrupt:
    print("interrupted", flush=True)
else:
    raise AssertionError("Slow generation did not raise KeyboardInterrupt")
finally:
    timer.cancel()
    timer.join()

result = process.generate_diagrams(loops=0, threads=int(sys.argv[2]))
assert result.report.completed and len(result.diagrams) == 1
print("recovered", flush=True)
"""
    result = subprocess.run(
        [sys.executable, "-c", script, str(MODEL_PATH), str(threads)],
        capture_output=True,
        check=False,
        text=True,
        timeout=20,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "interrupted\nrecovered" in result.stdout


@pytest.mark.parametrize("compose_tensors", [False, True])
def test_tensor_reduction_uses_host_expressions(compose_tensors):
    dimension, mu, nu = S("hep_test::D", "hep_test::mu", "hep_test::nu")
    space = Representation.mink(dimension)
    k, p = TensorName.vector("hep_test::k"), TensorName.vector("hep_test::p")
    k_vector, p_vector = k(space), p(space)
    numerator = (
        k(space(mu)).to_expression()
        * k(space(nu)).to_expression()
        * p(space(mu)).to_expression()
        * p(space(nu)).to_expression()
    )
    if compose_tensors:
        # Incremental tensor composition can encode the first scalar product
        # inside a weighted operand of the second dot. It must have the same
        # isotropic moment as the explicit indexed components.
        numerator = (
            k(space(mu)) * k(space(nu)) * p(space(mu)) * p(space(nu))
        ).to_expression()
    reducer = hep.TensorReducer(dimension, integrated=[k_vector.to_expression()])
    reduced = reducer.reduce(numerator)
    assert isinstance(reduced, TensorExpression)
    assert reduced.is_scalar
    expected = (
        dot(k_vector, k_vector) * dot(p_vector, p_vector) / dimension
    ).to_expression()
    assert (reduced.to_expression() - expected).expand() == E("0")
    scalar_reduced = hep.TensorReducer.feynkit(E("4")).reduce(E("3"))
    assert isinstance(scalar_reduced, TensorExpression)
    assert scalar_reduced.is_scalar
    assert scalar_reduced.to_expression() == E("3")


def test_kinematics_and_error_types():
    assert hep.kinematics.ThreeMomentum(3.0, 4.0, 0.0).on_shell().components() == (
        5.0,
        3.0,
        4.0,
        0.0,
    )
    jets = hep.kinematics.JetDefinition.anti_kt(0.4).cluster(
        [
            hep.FourMomentum(10.0, 10.0, 0.0, 0.0),
            hep.FourMomentum(5.0, 5.0, 0.0, 0.0),
        ]
    )
    assert len(jets) == 1
    assert jets[0].constituent_indices == [0, 1]
    assert jets[0].momentum.components() == (15.0, 15.0, 0.0, 0.0)
    with pytest.raises(hep.model.ModelError) as caught:
        hep.Model.from_json("{}")
    assert isinstance(caught.value, hep.FeynkitError)
