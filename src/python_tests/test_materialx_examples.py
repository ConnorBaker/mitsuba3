"""MaterialX integration, requiring the optional native 1.39 Python library."""


import numpy as np
import pytest

mx = pytest.importorskip('MaterialX')
from mitsuba.python.materialx import MaterialXError, load_materialx


def _material(category='open_pbr_surface'):
    doc = mx.createDocument()
    shader = doc.addNode(category, 'Surface', 'surfaceshader')
    doc.addMaterialNode('Paint', shader)
    return doc, shader


def test_empty_displacement_and_translator_defaults(variant_cuda_ad_rgb):
    doc, shader = _material()
    material = doc.getMaterialNodes()[0]
    # Mirror the explicit empty port in MaterialX 1.39.4's OpenPbr default.
    port = material.addInput('displacementshader', 'displacementshader')
    port.setValueString('')
    assert load_materialx(doc)['bsdf']['type'] == 'open_pbr_surface'
    material.removeInput('displacementshader')
    displacement = doc.addNode('displacement', 'Bumps', 'displacementshader')
    displacement.setInputValue('displacement', 0.1)
    material.setConnectedNode('displacementshader', displacement)
    with pytest.raises(MaterialXError, match='displacement'):
        load_materialx(doc)

    doc, shader = _material('standard_surface')
    shader.setInputValue('specular_rotation', 0.0)
    shader.setInputValue('transmission_extra_roughness', 0.0)
    assert load_materialx(doc, translate_standard_surface=True)['bsdf']['type'] == 'open_pbr_surface'
    assert shader.getInput('specular_rotation') is not None
    shader.setInputValue('specular_rotation', 0.125)
    with pytest.raises(MaterialXError, match='specular_rotation'):
        load_materialx(doc, translate_standard_surface=True)
