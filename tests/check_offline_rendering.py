"""Graph SVG and tensor MathML work without optional renderers, including in WASM."""

import builtins
import importlib
import itertools
import json
import math
import re
import sys
import xml.etree.ElementTree as ET

from symbolica.community import graph
from symbolica.community import hepkit as hep
from symbolica.community import tensor as spenso
from symbolica.core import S

original_import = builtins.__import__
original_import_module = importlib.import_module


def check_rendering_import(name):
    package = name.split(".")[0]
    if package == "typst":
        # Optional dependency probes must see the same error as an uninstalled
        # package, even when the native test environment includes typst-py.
        raise ModuleNotFoundError("No module named 'typst'", name="typst")
    if package in {"linnet", "gammaloop"}:
        raise AssertionError(f"rendering tried to import {name}")


def import_without_renderers(name, globals=None, locals=None, fromlist=(), level=0):
    check_rendering_import(name)
    return original_import(name, globals, locals, fromlist, level)


def import_module_without_renderers(name, package=None):
    check_rendering_import(name)
    return original_import_module(name, package)


def requires_optional_typst(operation):
    try:
        operation()
    except ImportError as error:
        assert "optional" in str(error) and "typst" in str(error), str(error)
    else:
        raise AssertionError("An outlined export accepted a missing Typst compiler")


builtins.__import__ = import_without_renderers
importlib.import_module = import_module_without_renderers
try:
    model = hep.Model.qcd()
    process = model.process(["g"], ["g"])
    assert "<svg" in process._repr_mimebundle_(include=["text/html"])["text/html"]
    inclusive = process.with_final_state_alternatives([["g"], ["u", "u~"]])
    combined = ET.fromstring(inclusive.render().to_svg())
    figures = combined.findall("{http://www.w3.org/2000/svg}svg")
    assert len(figures) == 2
    for figure in figures:
        assert float(figure.attrib["width"]) == float(
            figure.attrib["viewBox"].split()[2]
        )
    # Check both the compact process default and explicitly enlarged interaction blobs.
    # Check the rendered SVG: seed-only checks miss pins lost during layout.
    ns = "{http://www.w3.org/2000/svg}"
    for incoming, outgoing, config in (
        (["g"], ["g"], None),
        (["u", "u~"], ["u", "u~"], None),
        (["g", "g"], ["g", "g", "g"], None),
        (["u"] * 4, [], None),
        ([], ["u"] * 4, None),
        (["u", "u~"], ["u", "u~"], graph.RenderSettings(drawing=graph.DrawOptions(node_radius=5))),
        (["u", "u~"], ["u", "u~"], graph.RenderSettings(drawing=graph.DrawOptions(node_radius=6))),
    ):
        drawing = ET.fromstring(model.process(incoming, outgoing).render(config=config).to_svg())
        blob = drawing.find(ns + "circle")
        cx, cy, radius = (float(blob.attrib[k]) for k in ("cx", "cy", "r"))
        if config is None:
            assert math.isclose(radius, 1.15 * 13.5, abs_tol=0.01), radius
        else:
            assert radius >= 45, radius
        paths = [p for p in drawing.findall(ns + "path") if p.get("fill") == "none"]
        # A straight particle line can be emitted as several cubic segments.
        legs = []
        for path in paths:
            coords = list(map(float, re.findall(r"-?\d+(?:\.\d+)?", path.attrib["d"])))
            start, end = coords[:2], coords[-2:]
            if legs and math.dist(legs[-1][1], start) < 0.01:
                legs[-1][1] = end
            else:
                legs.append([start, end])
        assert len(legs) == len(incoming) + len(outgoing)
        tips = []
        for i, (start, end) in enumerate(legs):
            tip, contact = (start, end) if i < len(incoming) else (end, start)
            assert math.isclose(math.dist(contact, (cx, cy)), radius, abs_tol=0.01)
            assert math.dist(tip, contact) > 0.5 * radius
            tips.append(tip)
        if incoming and outgoing:
            left, right = tips[: len(incoming)], tips[len(incoming) :]
            assert all(x < cx for x, y in left)
            assert all(x > cx for x, y in right)
            for side in (left, right):
                assert all(a[1] < b[1] for a, b in itertools.pairwise(side))
        else:
            # One-sided processes surround the blob instead of occupying a side.
            xs, ys = zip(*tips)
            assert min(xs) < cx < max(xs) and min(ys) < cy < max(ys)
    ET.fromstring(model.process([], []).render().to_svg())
    amplitude = process.amplitude(
        loops=2, topology=hep.diagram.TopologyRules.amputated(), run=hep.diagram.Run(progress=None)
    )
    assert len(amplitude.diagrams) == 48
    assert "<svg" in amplitude._repr_mimebundle_(include=["text/html"])["text/html"]
    diagram = amplitude.diagrams[0]
    ET.fromstring(diagram.render().to_svg())
    ET.fromstring(
        diagram.render(
            config=graph.RenderSettings(layouts=graph.LayoutSettings(impred_steps=2)),
            style=hep.diagram.DiagramStyle(show_particle=False),
        ).to_svg()
    )
    expression = diagram.numerator_expression()
    assert isinstance(expression, spenso.TensorExpression)
    assert "<math" in expression.to_html()
    requires_optional_typst(expression.to_svg)
    # The remaining graph types also render without Typst graph plugins.
    ET.fromstring(process.render(style=hep.diagram.DiagramStyle(show_particle=False)).to_svg())
    network = spenso.TensorNetwork(spenso.TensorExpression(S("direct_svg_test::x") + 2))
    network_view = network.render(config=graph.RenderSettings(title="Native network"))
    assert isinstance(network_view, graph.DiagramView)
    network_snapshot = network_view.snapshot()
    assert isinstance(network_snapshot, graph.DiagramRender)
    ET.fromstring(network_snapshot.to_svg())
    requires_optional_typst(network_view.outlined)
    requires_optional_typst(network.to_linnest)
    scalar = hep.Model.phi3()
    cross = scalar.process(["phi"], ["phi", "phi"]).cross_section(
        loops=1, topology=hep.diagram.TopologyRules(max_vertices=2, self_loops=True),
        run=hep.diagram.Run(progress=None),
    ).diagrams[0]
    original = cross.to_json()
    sewn_identities = None
    for split in (False, True):
        svg = cross.render(style=hep.diagram.DiagramStyle(split_initial_state=split)).to_svg()
        root = ET.fromstring(svg)
        targets = [n for n in root.iter() if "data-linnet-kind" in n.attrib]
        identities = {
            (n.attrib["data-linnet-kind"], n.attrib["data-linnet-id"]) for n in targets
        }
        assert identities
        if sewn_identities is None:
            sewn_identities = identities
        else:
            assert identities == sewn_identities
        assert cross.to_json() == original
        edges = {e.id: e for e in cross.edges}
        for node in targets:
            detail = json.loads(node.attrib["data-linnet-detail"])
            if node.attrib["data-linnet-kind"] != "node":
                edge = edges[detail["edge"]]
                assert (detail["source"], detail["sink"]) == (edge.source, edge.target)
                assert detail["particle"] == edge.particle_name
    custom = json.loads(scalar.to_json())
    custom["particles"][0]["typstname"] = "alpha_1"
    custom["particles"][0]["antitypstname"] = "alpha_1"
    for parameter in custom["parameters"]:
        parameter["typstname"] = "beta_2"
        parameter.pop("texname", None)
    labelled = hep.Model.from_json(json.dumps(custom))
    assert labelled.particle("phi").typstname == "alpha_1"
    assert json.loads(labelled.to_json())["particles"][0]["typstname"] == "alpha_1"
    ET.fromstring(labelled.process(["phi"], ["phi"]).render().to_svg())
    parameter = labelled.parameter("g").symbol
    assert "beta_2" in parameter.to_typst()
    assert "g" in spenso.TensorExpression(parameter).to_latex()
    assert "mitex" not in parameter.to_typst()
    assert "<math" in spenso.TensorExpression(parameter).to_html()
    # Every authored Standard Model label must render without package access.
    standard = hep.Model.standard_model()
    ET.fromstring(standard.process([p.name for p in standard.particles], []).render().to_svg())
    all_parameters = sum(p.symbol for p in standard.parameters)
    assert "<math" in spenso.TensorExpression(all_parameters).to_html()
    assert not hasattr(sys.modules["symbolica.community"], "linnet")
    assert "linnet" not in sys.modules
    assert "typst" not in sys.modules
    print(
        "Offline QCD process, 48 two-loop diagrams, cross sections, networks, and MathML labels rendered; optional Typst export boundary checked"
    )
finally:
    builtins.__import__ = original_import
    importlib.import_module = original_import_module
