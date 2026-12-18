"""
Copyright 2023-2024 Blue Brain Project / EPFL

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from bluepyemodel.evaluation.evaluation import get_evaluator_from_access_point
from bluepyemodel.export_emodel.export_emodel import _write_hoc_file
from bluepyemodel.export_emodel.export_emodel import export_emodels_sonata


def test_export_emodels_sonata_passes_output_dir(tmp_path, monkeypatch):
    access_point = MagicMock()
    access_point.emodel_metadata.emodel = "L5PC"
    cell_evaluator = MagicMock()
    cell_model = MagicMock()
    cell_model.morphology.morph_modifiers = []
    cell_evaluator.cell_model = cell_model
    emodel = MagicMock()

    monkeypatch.setattr(
        "bluepyemodel.export_emodel.export_emodel.get_evaluator_from_access_point",
        MagicMock(return_value=cell_evaluator),
    )
    monkeypatch.setattr(
        "bluepyemodel.export_emodel.export_emodel.compute_responses",
        MagicMock(return_value=[emodel]),
    )
    monkeypatch.setattr(
        "bluepyemodel.export_emodel.export_emodel.select_emodels",
        MagicMock(return_value=[emodel]),
    )
    export_model = MagicMock()
    monkeypatch.setattr(
        "bluepyemodel.export_emodel.export_emodel._export_model_sonata",
        export_model,
    )

    output_dir = tmp_path / "sonata_out"
    export_emodels_sonata(
        access_point,
        only_validated=False,
        only_best=False,
        seeds=[7],
        map_function=map,
        output_dir=output_dir,
    )

    export_model.assert_called_once_with(
        cell_model,
        emodel,
        output_dir=output_dir,
        new_emodel_name=None,
    )


def test_export_emodels_sonata_stops_when_no_emodels_selected(monkeypatch):
    access_point = MagicMock()
    access_point.emodel_metadata.emodel = "L5PC"
    cell_evaluator = MagicMock()
    monkeypatch.setattr(
        "bluepyemodel.export_emodel.export_emodel.get_evaluator_from_access_point",
        MagicMock(return_value=cell_evaluator),
    )
    monkeypatch.setattr(
        "bluepyemodel.export_emodel.export_emodel.compute_responses",
        MagicMock(return_value=[MagicMock()]),
    )
    monkeypatch.setattr(
        "bluepyemodel.export_emodel.export_emodel.select_emodels",
        MagicMock(return_value=[]),
    )
    export_model = MagicMock()
    monkeypatch.setattr(
        "bluepyemodel.export_emodel.export_emodel._export_model_sonata",
        export_model,
    )

    export_emodels_sonata(access_point, seeds=[1])

    export_model.assert_not_called()


def _write_h5_probe_hoc(db, hoc_file, new_emodel_name):
    evaluator = get_evaluator_from_access_point(db)
    _write_hoc_file(
        evaluator.cell_model,
        db.get_emodels()[0],
        hoc_file,
        new_emodel_name=new_emodel_name,
    )
    return evaluator.cell_model.morphology.morphology_path


def test_sbo_template_h5_load_reports_missing_morphio_read(db, tmp_path):
    """An h5 load without morphio_read reports the missing simulator procedure."""
    hoc_file = tmp_path / "h5missing.hoc"
    morphology_path = _write_h5_probe_hoc(db, hoc_file, "h5missing")

    from neuron import h

    h.load_file(str(hoc_file))
    with pytest.raises(Exception, match="morphio_read"):
        h.h5missing(0, str(Path(morphology_path).parent), "missing.h5")


def test_sbo_template_loads_h5_through_morphio_read(db, tmp_path):
    """The h5 branch calls the simulator's Python morphio_read procedure."""
    hoc_file = tmp_path / "h5probe.hoc"
    morphology_path = _write_h5_probe_hoc(db, hoc_file, "h5probe")
    morphology_dir = Path(morphology_path).parent
    morphology_name = 'morph"\\probe.h5'

    stub_file = tmp_path / "morphio_stub.hoc"
    stub_file.write_text("""strdef morphio_read_path
proc morphio_read() { localobj morph, import
  morphio_read_path = $s2
  morph = new Import3d_Neurolucida3()
  morph.quiet = 1
  morph.input(\"%s\")
  import = new Import3d_GUI(morph, 0)
  import.instantiate($o1)
}
""" % morphology_path)

    from neuron import h

    h.load_file(str(stub_file))
    h.load_file(str(hoc_file))
    h5_cell = h.h5probe(0, str(morphology_dir), morphology_name)
    h5_sections = [str(section).split("].", 1)[1] for section in h5_cell.all]

    asc_cell = h.h5probe(0, str(morphology_dir), Path(morphology_path).name)
    assert h5_sections == [str(section).split("].", 1)[1] for section in asc_cell.all]
    assert str(h.morphio_read_path) == str(morphology_dir / morphology_name)
