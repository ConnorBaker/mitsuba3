"""Load an OpenPBR surface from a MaterialX 1.39 document.

Use ``shape.update(load_materialx("look.mtlx", material="Paint"))`` before
``mi.load_dict``. The result is a plain dict containing a BSDF and optionally
an area emitter. MaterialX is imported only on demand. The document reader,
type validation, nodedefs, connectivity and optional Standard Surface
translation are provided by the official MaterialX Python package.
"""

from functools import lru_cache
import math
import operator
from pathlib import Path


class MaterialXError(ValueError):
    """A MaterialX graph cannot be represented by the selected surface model."""


@lru_cache(maxsize=1)
def _libraries():
    try:
        import MaterialX as mx
    except ImportError as exc:
        raise MaterialXError("load_materialx requires the MaterialX 1.39 Python package.") from exc
    library = mx.createDocument()
    mx.loadLibraries(mx.getDefaultDataLibraryFolders(),
                     mx.getDefaultDataSearchPath(), library)
    definition = library.getNodeDef("ND_open_pbr_surface_surfaceshader")
    if definition is None or definition.getVersionString() != '1.1':
        raise MaterialXError("MaterialX standard libraries with OpenPBR 1.1 are required.")
    return mx, library


def _validate(doc):
    ok, message = doc.validate()
    if not ok:
        raise MaterialXError(f"Invalid MaterialX document: {message.strip()}")


def _shader(source, material, translate):
    mx, library = _libraries()
    if isinstance(source, mx.Document):
        # Standard Surface translation changes graph connections in place.
        doc = source.copy()
        directory = Path(source.getSourceUri()).resolve().parent if source.getSourceUri() else None
    else:
        path = Path(source).resolve(strict=True)
        directory = path.parent
        doc = mx.createDocument()
        mx.readFromXmlFile(doc, str(path))
    doc.setDataLibrary(library)
    _validate(doc)
    materials = doc.getMaterialNodes()
    if material:
        materials = [node for node in materials if node.getNamePath() == material]
    if len(materials) != 1:
        raise MaterialXError(f"Expected exactly one surface material for {material!r}, "
                             f"found {len(materials)}. Select a material by name.")
    selected = materials[0]
    for port in selected.getInputs():
        # MaterialX 1.39.4 ships OpenPbr/open_pbr_default.mtlx with an
        # empty displacement port. A connected displacement still changes
        # the geometry and must never be treated as a surface input.
        if (port.getName() == 'displacementshader' and port.hasValueString()
                and not port.getValueString() and not port.getConnectedNode()):
            continue
        if port.getName() != 'surfaceshader':
            raise MaterialXError(f"Unsupported material connection {port.getNamePath()}.")
    shaders = mx.getShaderNodes(selected)
    if len(shaders) != 1:
        raise MaterialXError(f"Expected one surface shader on {selected.getNamePath()}.")
    shader = shaders[0]
    if shader.getCategory() == 'standard_surface' and translate:
        from MaterialX import PyMaterialXGenShader as gen
        # Only permit explicitly connected inputs the official translator
        # knows about. It would otherwise silently discard, e.g., normals.
        translation = library.getNodeDef('ND_standard_surface_to_open_pbr_surface')
        if translation is None:
            raise MaterialXError("No Standard Surface to OpenPBR translation library.")
        for port in shader.getInputs():
            if not translation.getInput(port.getName()):
                # The library's own documents often spell out rotation
                # and extra roughness at their exact nodedef defaults.
                default = shader.getNodeDef().getActiveInput(port.getName())
                if (default and port.hasValueString() and default.hasValueString()
                        and port.getValue() == default.getValue()
                        and not port.getConnectedNode()):
                    shader.removeInput(port.getName())
                    continue
                raise MaterialXError(f"Unsupported translation input {port.getNamePath()}.")
            if port.getName() == 'opacity':
                if not port.hasValueString() or len(set(port.getValue())) > 1:
                    raise MaterialXError("Only scalar Standard Surface opacity is supported.")
        gen.ShaderTranslator.create().translateShader(shader, 'open_pbr_surface')
        graphs = {p.getNodeGraphString() for p in shader.getInputs() if p.hasNodeGraphString()}
        for name in graphs:
            doc.getNodeGraph(name).flattenSubgraphs(
                filter=lambda n: n.getCategory() == 'standard_surface_to_open_pbr_surface')
        _validate(doc)
    if shader.getCategory() != 'open_pbr_surface':
        raise MaterialXError(f"Unsupported surface {shader.getCategory()!r}. "
                             "Standard Surface translation requires translate_standard_surface=True.")
    node_def = shader.getNodeDef()
    if not node_def or node_def.getVersionString() != '1.1':
        raise MaterialXError("Expected the OpenPBR 1.1 surface definition.")
    return doc, shader, directory


def _literal(value):
    if isinstance(value, tuple):
        return 'rgb(' + ','.join(map(str, value)) + ')'
    return f'({float(value)!r})'


def _expression(template, op, *values):
    """Constant-fold literal inputs, otherwise emit a Mitsuba math Field."""
    if not any(isinstance(v, dict) for v in values):
        if any(isinstance(v, tuple) for v in values):
            return tuple(op(*(v[i] if isinstance(v, tuple) else v for v in values))
                         for i in range(3))
        return op(*values)
    node = {'type': 'math'}
    args = []
    for v in values:
        if isinstance(v, dict):
            i = len(node) - 1
            node[f'in{i}'] = v
            args.append(f'in[{i}]')
        else:
            args.append(_literal(v))
    node['expr'] = template.format(*args)
    return node


_BINARY = {
    'add': ('{0} + {1}', operator.add),
    'subtract': ('{0} - {1}', operator.sub),
    'multiply': ('{0} * {1}', operator.mul),
    'divide': ('{0} / {1}', operator.truediv),
    'power': ('pow({0}, {1})', math.pow),
    'min': ('min({0}, {1})', min),
    'max': ('max({0}, {1})', max),
}
_LINEAR = ('', 'lin_rec709', 'lin_rec709_scene', 'lin_rec709_display', 'linear', 'data')
_SRGB = ('srgb_texture', 'srgb_rec709_scene', 'srgb_rec709_display')


def _linear(value, space):
    if space in _LINEAR:
        return value
    if space not in _SRGB:
        raise MaterialXError(f"Unsupported color space {space!r}.")
    return _expression('({0} <= 0.04045 ? {0}/12.92 : pow(({0}+0.055)/1.055, 2.4))',
                       lambda x: x / 12.92 if x <= 0.04045 else ((x + .055) / 1.055)**2.4,
                       value)


def _field(value):
    if isinstance(value, tuple):
        return {'type': 'rgb', 'value': list(value)}
    return value


class _Graph:
    def __init__(self, directory, uv_origin):
        self.directory = directory
        if uv_origin not in ('lower_left', 'upper_left'):
            raise MaterialXError("uv_origin must be 'lower_left' or 'upper_left'.")
        self.uv_origin = uv_origin
        self.cache = {}

    def value(self, node, key):
        port = node.getInput(key)
        if port is None:
            port = node.getNodeDef().getActiveInput(key)
        if not port:
            raise MaterialXError(f"Missing input {node.getNamePath()}/{key}.")
        if port.hasInterfaceName():
            port = port.getInterfaceInput()
        source = port.getConnectedNode()
        if source:
            path = source.getNamePath()
            if source.getType() == 'multioutput':
                raise MaterialXError(f"Unsupported multi-output connection {path}.")
            if path not in self.cache:
                self.cache[path] = self.evaluate(source)
            return self.cache[path]
        if not port.hasValueString():
            raise MaterialXError(f"Unresolved MaterialX input {port.getNamePath()}.")
        value = port.getValue()
        kind = port.getType()
        if kind in ('color3', 'vector3'):
            value = tuple(map(float, value))
            return _linear(value, port.getActiveColorSpace()) if kind == 'color3' else value
        if kind in ('string', 'boolean', 'integer', 'float'):
            return value
        raise MaterialXError(f"Unsupported input type {kind} at {port.getNamePath()}.")

    def image(self, node):
        if node.getType() not in ('color3', 'float'):
            raise MaterialXError(f"Unsupported image output at {node.getNamePath()}.")
        file = node.getInput('file')
        if file is None or not file.hasValueString():
            raise MaterialXError(f"Image {node.getNamePath()} needs a single file.")
        path = Path(file.getResolvedValueString())
        if not path.is_absolute():
            if self.directory is None:
                raise MaterialXError(f"Relative image {path} requires a source directory.")
            path = self.directory / path
        if not path.is_file():
            raise MaterialXError(f"Missing image {path}.")
        uv = node.getInput('texcoord')
        if uv is not None:
            source = uv.getConnectedNode()
            if not source or source.getCategory() != 'texcoord' or self.value(source, 'index') != 0:
                raise MaterialXError(f"Expected primary UVs at {node.getNamePath()}.")
        u, v = (self.value(node, axis + 'addressmode') for axis in 'uv')
        wrap = {'periodic': 'repeat', 'clamp': 'clamp', 'mirror': 'mirror'}
        filters = {'closest': 'nearest', 'linear': 'bilinear'}
        mode = self.value(node, 'filtertype')
        if u != v or u not in wrap or mode not in filters:
            raise MaterialXError(f"Unsupported image addressing or filtering at {node.getNamePath()}.")
        for port in node.getInputs():
            if port.getName() not in ('file', 'texcoord', 'uaddressmode', 'vaddressmode',
                                      'filtertype', 'default'):
                raise MaterialXError(f"Unsupported image parameter {port.getNamePath()}.")
        space = file.getActiveColorSpace() or node.getActiveColorSpace()
        if space not in _LINEAR + _SRGB:
            raise MaterialXError(f"Unsupported image color space {space!r}.")
        if space in _SRGB and path.suffix.lower() not in ('.jpg', '.jpeg', '.png'):
            raise MaterialXError("sRGB decoding requires a tagged PNG or JPEG image.")
        # The bitmap field decodes sRGB before bilinear filtering. Keep raw
        # access for linear and non-color data.
        image = {'type': 'bitmap', 'filename': str(path.resolve()),
                 'filter_type': filters[mode], 'wrap_mode': wrap[u],
                 'raw': space not in _SRGB}
        if self.uv_origin == 'lower_left':
            # The MaterialX image node assigns UV (0, 0) to the lower
            # left. Mitsuba's bitmap addresses row zero at the top.
            import mitsuba as mi
            image['to_uv'] = mi.ScalarTransform4f().translate([0, 1, 0]).scale([1, -1, 1])
        if node.getType() == 'float':
            return {'type': 'math', 'expr': 'in[0].r', 'in0': image}
        return image

    def evaluate(self, node):
        op = node.getCategory()

        def read(key):
            return self.value(node, key)

        if op == 'image':
            return self.image(node)
        if op == 'constant':
            return read('value')
        if op == 'dot':
            return read('in')
        if op == 'convert':
            src = node.getInput('in').getType()
            dst = node.getType()
            if src == dst or (src in ('color3', 'vector3', 'float')
                              and dst in ('color3', 'vector3')):
                return read('in')
        if op in _BINARY:
            return _expression(*_BINARY[op], read('in1'), read('in2'))
        if op == 'mix':
            return _expression('lerp({0}, {1}, {2})', lambda x, y, t: x + t * (y - x),
                               read('bg'), read('fg'), read('mix'))
        if op == 'clamp':
            return _expression('clip({0}, {1}, {2})', lambda x, a, b: min(b, max(a, x)),
                               read('in'), read('low'), read('high'))
        if op == 'invert':
            return _expression('{0} - {1}', operator.sub, read('amount'), read('in'))
        if op == 'dotproduct':
            product = _expression(*_BINARY['multiply'], read('in1'), read('in2'))
            if isinstance(product, tuple):
                return sum(product)
            return _expression('3 * mean({0})', lambda x: 3 * x, product)
        if op == 'extract':
            value, index = read('in'), read('index')
            if index in (0, 1, 2):
                if isinstance(value, tuple):
                    return value[index]
                return _expression('{0}.' + 'rgb'[index], lambda x: x, value)
        if op in ('ifgreater', 'ifgreatereq', 'ifequal'):
            a, b = read('value1'), read('value2')
            sign, test = {'ifgreater': ('>', operator.gt), 'ifgreatereq': ('>=', operator.ge),
                          'ifequal': ('==', operator.eq)}[op]
            if not isinstance(a, dict) and not isinstance(b, dict):
                return read('in1' if test(a, b) else 'in2')
            return _expression('({0} ' + sign + ' {1} ? {2} : {3})', None,
                               a, b, read('in1'), read('in2'))
        raise MaterialXError(f"Unsupported node {op!r} at {node.getNamePath()}.")


_SURFACE = ('base_weight', 'base_color', 'base_diffuse_roughness', 'base_metalness',
            'specular_weight', 'specular_color', 'specular_roughness', 'specular_ior',
            'specular_roughness_anisotropy', 'transmission_weight', 'transmission_color',
            'coat_weight', 'coat_color', 'coat_roughness', 'coat_ior',
            'fuzz_weight', 'fuzz_color', 'fuzz_roughness', 'geometry_opacity')


def load_materialx(source, material=None, *, translate_standard_surface=False,
                   layer_model='openpbr', luminance_scale=None, directory=None,
                   uv_origin='lower_left'):
    """Return shape properties for a MaterialX document or file.

    The default accepts the paired OpenPBR RGB surface subset. Select
    ``layer_model='cycles'`` for Cycles coat/fuzz attenuation. The optional
    Standard Surface translation uses MaterialX's own approximate translation
    graph and is never automatic. Emissive graphs require an explicit scene
    radiance per nit. Relative files resolve against the source document or
    the optional directory. By default UVs follow the MaterialX lower-left
    convention. Select ``uv_origin='upper_left'`` for geometry loaders that
    already flip V. Input documents are left untouched.
    """
    doc, shader, root = _shader(source, material, translate_standard_surface)
    graph = _Graph(Path(directory) if directory is not None else root, uv_origin)
    names = {p.getName() for p in shader.getInputs()}

    def value(key):
        return graph.value(shader, key)

    if layer_model not in ('openpbr', 'cycles'):
        raise MaterialXError("layer_model must be 'openpbr' or 'cycles'.")
    for key in ('subsurface_weight', 'thin_film_weight', 'geometry_thin_walled',
                'transmission_dispersion_scale', 'transmission_depth',
                'coat_roughness_anisotropy'):
        if value(key):
            raise MaterialXError(f"Unsupported active OpenPBR input {key!r}.")
    for key in ('geometry_normal', 'geometry_coat_normal', 'geometry_tangent',
                'geometry_coat_tangent'):
        if key in names:
            raise MaterialXError(f"Unsupported OpenPBR direction input {key!r}.")
    if value('coat_weight') and value('coat_darkening') != 1:
        raise MaterialXError("Custom coat_darkening is unsupported.")
    layered = value('coat_weight') or value('fuzz_weight')
    if layered and layer_model != 'cycles':
        raise MaterialXError("Coat and fuzz require explicit layer_model='cycles'.")
    params = {'type': 'open_pbr_surface'}
    if layered:
        params['layer_model'] = layer_model
    for name in _SURFACE:
        if name in names:
            params[name] = _field(value(name))
    result = {'bsdf': params}
    intensity = value('emission_luminance')
    if intensity:
        if layered:
            raise MaterialXError("Directional coat or fuzz attenuation of emission is unsupported.")
        if luminance_scale is None or not math.isfinite(luminance_scale) or luminance_scale <= 0:
            raise MaterialXError("Emissive OpenPBR requires a positive luminance_scale.")
        emission = value('emission_color')
        for factor in (intensity, luminance_scale, value('geometry_opacity')):
            emission = _expression(*_BINARY['multiply'], emission, factor)
        result['emitter'] = {'type': 'area', 'twosided': True, 'radiance': _field(emission)}
    return result
