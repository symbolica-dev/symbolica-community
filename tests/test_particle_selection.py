"""Verify HEPKit particle restrictions on immutable generation requests."""

import pytest
from symbolica.community import hepkit as hep


def test_particle_selection_includes_antiparticles_and_matches_complement():
    model = hep.Model.standard_model()
    process = model.process(["e-", "e+"], ["a", "a"])
    request = process.amplitude_request(loops=0)
    selected = request.only_particles([model.particle("e-"), 22])
    diagrams = selected.generate_diagrams()
    assert len(diagrams) == 2
    assert {d.id for d in diagrams} == {
        d.id for d in request.generate_diagrams()
    }
    assert len(selected.only_particles([]).generate_diagrams()) == 0
    assert len(selected.generate_diagrams()) == 2
    assert len(request.generate_diagrams()) == 2


def test_particle_restrictions_compose_on_a_new_request():
    model = hep.Model.standard_model()
    process = model.process(["e-", "e+"], ["a", "a"])
    selected = process.amplitude_request(loops=0, only_particles=["e-", "a"])
    original = repr(selected.restrict())
    excluded = selected.exclude_particles(["e-"])
    assert repr(selected.restrict()) == original
    assert repr(excluded.restrict()) != original
    with pytest.raises(hep.diagram.GenerationError):
        selected.only_particles(["missing_particle"])


def test_selected_loop_species_match_an_independent_particle_veto():
    model = hep.Model.standard_model()
    process = model.process(["a"], ["a"])
    request = process.amplitude_request(loops=1, max_vertices=2)
    selected = request.only_particles(["e-", "a"])
    veto = [p for p in model.particles if abs(p.pdg_code) not in {11, 22}]
    excluded = request.exclude_particles(veto)
    selected_ids = {d.id for d in selected.generate_diagrams()}
    assert selected_ids
    assert selected_ids == {d.id for d in excluded.generate_diagrams()}
    assert len(selected_ids) < len(request.generate_diagrams())
