"""Load an OpenPBR surface from a MaterialX 1.39 document.

Use ``shape.update(load_materialx("look.mtlx", material="Paint"))`` before
``mi.load_dict``. The result is a plain dict containing a BSDF and optionally
an area emitter. MaterialX is imported only on demand. The document reader,
type validation, nodedefs, connectivity and optional Standard Surface
translation are provided by the official MaterialX Python package.
"""

import colorsys
from functools import lru_cache
import math
import operator
from pathlib import Path
import re


class MaterialXError(ValueError):
    """A MaterialX graph cannot be represented by the selected surface model."""


# MaterialX 1.39.6 keeps the 1.1.1 interface and rewrites the thin-wall
# scattering mixture to use the same forward weight already used here.
# Keep the supported definitions explicit.
_OPENPBR_VERSIONS = ('1.1', '1.1.1', '1.1.2')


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
    if definition is None or definition.getVersionString() not in _OPENPBR_VERSIONS:
        versions = ", ".join(_OPENPBR_VERSIONS)
        raise MaterialXError(f"MaterialX standard libraries with OpenPBR {versions} are required.")
    return mx, library


def _validate(doc):
    ok, message = doc.validate()
    if not ok:
        raise MaterialXError(f"Invalid MaterialX document: {message.strip()}")


def _look(doc, name):
    """Resolve an explicitly selected Look or nested LookGroup."""
    if name is None:
        looks = doc.getLooks()
        if len(looks) != 1:
            raise MaterialXError(f"Expected one MaterialX look, found {len(looks)}.")
        return looks[0]
    visited = set()
    while group := doc.getLookGroup(name):
        if name in visited:
            raise MaterialXError(f"Cyclic MaterialX look group {name!r}.")
        visited.add(name)
        members = group.getLooks().replace(',', ' ').split()
        # The 1.39.4 C++ API exposes 'active'. The Geometry Extensions
        # document uses 'default' for the fallback when none is active.
        choice = group.getActiveLook() or group.getAttribute('default')
        if not choice and len(members) == 1:
            choice = members[0]
        if choice not in members:
            raise MaterialXError(f"Select one declared look in MaterialX group {name!r}.")
        name = choice
    selected = doc.getLook(name)
    if selected is None:
        raise MaterialXError(f"Expected one MaterialX look for {name!r}, found none.")
    return selected


def _matches_geometry(mx, element, geometry):
    """Native path and collection predicates shared by assignments and GeomInfo."""
    if element.hasCollectionString():
        if element.hasGeom():
            raise MaterialXError(f"Specify either geom or collection at {element.getNamePath()}.")
        collection = element.getCollection()
        if not collection:
            raise MaterialXError(f"Missing collection at {element.getNamePath()}.")
        return collection.matchesGeomString(geometry)
    if not element.hasGeom():
        return False
    # GeomElement.getActiveGeom is not exposed by the Python bindings.
    resolver = element.createStringResolver()
    paths = resolver.resolve(element.getGeom(), mx.GEOMNAME_TYPE_STRING)
    return mx.geomStringsMatch(paths, geometry, True)


def _material(mx, doc, material, geometry, look):
    materials = doc.getMaterialNodes()
    if geometry is None:
        if look is not None:
            raise MaterialXError("A MaterialX look requires a geometry path.")
        if material:
            materials = [node for node in materials if node.getNamePath() == material]
        if len(materials) != 1:
            raise MaterialXError(f"Expected exactly one surface material for {material!r}, "
                                 f"found {len(materials)}. Select a material by name.")
        return materials[0]

    if material:
        raise MaterialXError("Select a material by name or by geometry, not both.")
    if not isinstance(geometry, str) or not geometry.strip() or ',' in geometry:
        raise MaterialXError("Expected one nonempty MaterialX geometry path.")
    selected = _look(doc, look)
    if selected.getActiveVariantAssigns():
        raise MaterialXError(f"Variant assignments in look {selected.getNamePath()} are unsupported.")

    # MaterialX.GeomExts: inherit the base, then apply local assignments
    # in document order. getActiveMaterialAssigns lists descendants first.
    matches = [a for item in reversed(list(selected.traverseInheritance()))
               for a in item.getMaterialAssigns() if _matches_geometry(mx, a, geometry)]
    if not matches or (look is None and len({a.getMaterial() for a in matches}) != 1):
        raise MaterialXError(f"Expected one material binding for {geometry!r} in "
                             f"{selected.getNamePath()!r}, found {len(matches)}. "
                             "Name the look explicitly to resolve ordered overrides.")
    binding = matches[-1]
    # 'exclusive' defaults to true in the spec. The native getter alone
    # returns false also when the attribute is absent.
    if len(matches) > 1 and binding.hasAttribute('exclusive') and not binding.getExclusive():
        raise MaterialXError(f"Nonexclusive layered assignment for {geometry!r} is unsupported.")
    if binding.getChildren():
        raise MaterialXError(f"Unsupported assignment override for {geometry!r}.")
    node = binding.getReferencedMaterial()
    if node is None or node not in materials:
        raise MaterialXError(f"Unresolved material binding {binding.getNamePath()!r}.")
    return node


def _translation_inputs(shader):
    """Expose each source as a unique output of one private graph.

    MaterialX 1.39.4 ShaderTranslator uses the first output's graph as
    its workspace, looks up all incoming nodes there by local name and
    removes their outputs. Direct node links have no output to consume.
    Native graph interfaces keep direct links, shared outputs and nodes
    with the same name in different graphs distinct.
    """
    workspace = None
    for index, port in enumerate(shader.getInputs()):
        if not port.getConnectedNode():
            continue
        if workspace is None:
            workspace = shader.getDocument().addNodeGraph()
        name = f'input{index}'
        kind = port.getType()
        inlet = workspace.addInput(name, kind)
        inlet.copyContentFrom(port)
        node = workspace.addNode('dot', f'pass{index}', kind)
        node.addInput('in', kind).setInterfaceName(name)
        output = workspace.addOutput(f'out{index}', kind)
        output.setConnectedNode(node)
        port.setConnectedOutput(output)


def _read_document(mx, path):
    """Keep the actual source file on every imported MaterialX scope."""
    options = mx.XmlReadOptions()
    options.parentXIncludes = [str(path)]

    def read_include(doc, filename, search, include_options):
        resolved = Path(search.find(filename).asString()).resolve()
        parents = include_options.parentXIncludes[:-1]
        if str(resolved) in parents:
            raise MaterialXError(f"MaterialX XInclude cycle at {resolved}.")
        # MaterialX stores the first parent as the source URI and uses its
        # directory for the next include. Put this file first and keep the
        # canonical ancestors for cycle detection.
        include_options.parentXIncludes = [str(resolved), *parents]
        mx.readFromXmlFile(doc, str(resolved), search, include_options)

    options.readXIncludeFunction = read_include
    doc = mx.createDocument()
    mx.readFromXmlFile(doc, str(path), mx.FileSearchPath(), options)
    return doc


def _shader(source, material, translate, *, geometry=None, look=None):
    mx, library = _libraries()
    if isinstance(source, mx.Document):
        # Standard Surface translation changes graph connections in place.
        doc = source.copy()
        directory = Path(source.getSourceUri()).resolve().parent if source.getSourceUri() else None
    else:
        path = Path(source).resolve(strict=True)
        directory = path.parent
        doc = _read_document(mx, path)
    doc.setDataLibrary(library)
    # MaterialX copies file ports during shader translation and compound
    # expansion. Preserve the source and prefix of the original spelling.
    for element in doc.traverseTree():
        if (isinstance(element, mx.ValueElement) and element.getType() == 'filename'
                and element.hasValueString()):
            element.setSourceUri(element.getActiveSourceUri())
            element.setFilePrefix(element.getActiveFilePrefix())
    _validate(doc)
    selected = _material(mx, doc, material, geometry, look)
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
        # Standard Surface and OpenPBR share world-space normal inputs. The
        # translator omits these ports, so preserve supported connections
        # across translation and reject any other genuinely unmapped input.
        translation = library.getNodeDef('ND_standard_surface_to_open_pbr_surface')
        if translation is None:
            raise MaterialXError("No Standard Surface to OpenPBR translation library.")
        normals = {}
        for port in shader.getInputs():
            if port.getName() in ('normal', 'coat_normal'):
                source_node = port.getConnectedNode()
                if source_node and source_node.getCategory() == 'normalmap':
                    normals['geometry_' + port.getName()] = dict(
                        (key, port.getAttribute(key)) for key in port.getAttributeNames())
                    shader.removeInput(port.getName())
                    continue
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
                upstream = port.getConnectedNode()
                gray = (upstream and upstream.getCategory() == 'convert'
                        and upstream.getInput('in') and upstream.getInput('in').getType() == 'float')
                if not gray and (not port.hasValueString() or len(set(port.getValue())) > 1):
                    raise MaterialXError("Only scalar Standard Surface opacity is supported.")
        _translation_inputs(shader)
        try:
            gen.ShaderTranslator.create().translateShader(shader, 'open_pbr_surface')
        except (LookupError, RuntimeError) as exc:
            raise MaterialXError(f"Cannot translate {shader.getNamePath()}: {exc}") from exc
        graphs = {p.getNodeGraphString() for p in shader.getInputs() if p.hasNodeGraphString()}
        for name in graphs:
            doc.getNodeGraph(name).flattenSubgraphs(
                filter=lambda n: n.getCategory() == 'standard_surface_to_open_pbr_surface')
        for name, attributes in normals.items():
            port = shader.addInput(name, 'vector3')
            for key, value in attributes.items():
                port.setAttribute(key, value)
        _validate(doc)
    if shader.getCategory() != 'open_pbr_surface':
        raise MaterialXError(f"Unsupported surface {shader.getCategory()!r}. "
                             "Standard Surface translation requires translate_standard_surface=True.")
    node_def = shader.getNodeDef()
    if not node_def or node_def.getVersionString() not in _OPENPBR_VERSIONS:
        raise MaterialXError("Expected an OpenPBR 1.1 or 1.1.1 surface definition.")
    # Expand only standard library implementations. MaterialX resolves their
    # interfaces, units, geometry properties and nested graphs. The library
    # is shared across calls and must remain read-only.
    # Expand compound adjustments before their component operations. In
    # particular separate2/3 lower their named outputs to scalar extracts.
    stages = (
        {'colorcorrect', 'overlay'},
        {'tiledimage', 'place2d', 'checkerboard', 'circle', 'distance',
         'trianglewave', 'ramp4', 'contrast', 'range', 'saturate', 'hsvadjust',
         'safepower', 'reflect'},
        {'separate2', 'separate3'},
    )
    for graph in [doc, *(g for g in doc.getNodeGraphs() if g.getDocument() == doc)]:
        for stage in stages:
            def standard_graph(node, allowed=stage):
                if node.getCategory() not in allowed:
                    return False
                definition = node.getNodeDef()
                if not definition or definition.getDocument() != library:
                    return False
                impl = node.getImplementation()
                return isinstance(impl, mx.NodeGraph) and impl.getDocument() == library

            if any(standard_graph(n) for n in graph.getNodes()):
                graph.flattenSubgraphs(filter=standard_graph)
    _validate(doc)
    return doc, shader, directory


def _literal(value):
    if isinstance(value, tuple):
        if len(value) == 2:
            value = (*value, 0.)
        return 'rgb(' + ','.join(map(str, value)) + ')'
    return f'({float(value)!r})'


def _expression(template, op, *values):
    """Constant-fold literal inputs, otherwise emit a Mitsuba math Field."""
    if not any(isinstance(v, dict) for v in values):
        size = next((len(v) for v in values if isinstance(v, tuple)), None)
        try:
            if size is not None:
                return tuple(op(*(v[i] if isinstance(v, tuple) else v for v in values))
                             for i in range(size))
            return op(*values)
        except (ArithmeticError, ValueError) as exc:
            raise MaterialXError(f"Invalid constant expression {template}: {exc}") from exc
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
    # The standard library GLSL implementation uses mod, including for
    # negative arguments. fmod() would truncate the quotient toward zero.
    'modulo': ('{0} - {1} * floor({0} / {1})', operator.mod),
    'power': ('pow({0}, {1})', math.pow),
    'min': ('min({0}, {1})', min),
    'max': ('max({0}, {1})', max),
}
_UNARY = {
    'absval': ('abs({0})', abs),
    'floor': ('floor({0})', lambda v: float(math.floor(v))),
    'ceil': ('ceil({0})', lambda v: float(math.ceil(v))),
    'sign': ('({0} == 0 ? 0 : sign({0}))', lambda v: float((v > 0) - (v < 0))),
    'sqrt': ('sqrt({0})', math.sqrt),
}


def _combine(*components):
    if not any(isinstance(c, dict) for c in components):
        return components
    if len(components) == 2:
        components = (*components, 0.)
    return _expression('rgb({0}, {1}, {2})', None, *components)


def _component(value, index):
    if isinstance(value, tuple):
        return value[index]
    return _expression('{0}.' + 'rgb'[index], lambda x: x, value)


def _dot(a, b, size):
    product = _expression(*_BINARY['multiply'], a, b)
    if isinstance(product, tuple):
        return sum(product)
    return _expression(' + '.join('{0}.' + c for c in 'rgb'[:size]),
                       lambda x: size * x, product)


def _hsv(value, to_rgb):
    # MaterialX stdlib/genglsl/lib/mx_hsv.glsl treats near-gray HSV as
    # achromatic, wraps hue, and reports zero saturation for nonpositive V.
    if isinstance(value, dict):
        if to_rgb:
            return _expression('{0}.g < 0.0001 ? {0}.b : hsv_to_rgb({0})', None, value)
        return _expression(
            'tmp[0] = max({0}.r, max({0}.g, {0}.b)); '
            'tmp[0] > 0 ? rgb_to_hsv({0}) : rgb(0, 0, tmp[0])', None, value)
    if not isinstance(value, tuple):
        value = (value,) * 3
    if to_rgb:
        h, s, v = value
        return (v,) * 3 if s < .0001 else colorsys.hsv_to_rgb(h % 1, s, v)
    return colorsys.rgb_to_hsv(*value) if max(value) > 0 else (0., 0., max(value))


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


def _reconstruct_color(value, *, radiance=False):
    # Only the adapter knows whether a math expression represents Color3.
    # Keep all its intermediate operations (including image filtering) in
    # scene-linear RGB. The parser already handles literal RGB sockets.
    if isinstance(value, dict) and value['type'] != 'rgb':
        role = 'blender_rgb_radiance' if radiance else 'blender_rgb_reflectance'
        return {'type': role, 'color': value}
    return value


def _emissive(name, value):
    """Keep unbounded HDR values and enforce the OpenPBR lower bound."""
    if isinstance(value, dict):
        return _expression(*_BINARY['max'], value, 0.)
    values = value if isinstance(value, tuple) else (value,)
    if any(not math.isfinite(v) or v < 0. for v in values):
        raise MaterialXError(f"OpenPBR {name} must be finite and nonnegative.")
    return value


class _Graph:
    def __init__(self, directory, uv_origin, *, source_uri='', includes_resolved=False,
                 geometry=None, geom_infos=()):
        self.directory = directory
        self.source_uri = source_uri
        self.includes_resolved = includes_resolved
        if uv_origin not in ('lower_left', 'upper_left'):
            raise MaterialXError("uv_origin must be 'lower_left' or 'upper_left'.")
        self.uv_origin = uv_origin
        self.geometry = geometry
        self.tokens = {}
        self.geom_props = {}
        for info in geom_infos:
            for items, values in ((info.getTokens(), self.tokens),
                                  (info.getGeomProps(), self.geom_props)):
                for item in items:
                    key = item.getName()
                    if key in values:
                        raise MaterialXError(f"Conflicting GeomInfo {key!r} for {geometry!r}.")
                    values[key] = item
        self.cache = {}
        self.uv_cache = {}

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
        if kind in ('color3', 'vector3', 'vector2'):
            value = tuple(map(float, value))
            return _linear(value, port.getActiveColorSpace()) if kind == 'color3' else value
        if kind in ('string', 'boolean', 'integer', 'float'):
            return value
        raise MaterialXError(f"Unsupported input type {kind} at {port.getNamePath()}.")

    def _uv(self, node, key):
        """Represent constant and affine UV fields by two rows [u, v, offset]."""
        import numpy as np

        port = node.getInput(key) or node.getNodeDef().getActiveInput(key)
        if port and port.hasInterfaceName():
            port = port.getInterfaceInput()
        if not port:
            raise MaterialXError(f"Missing UV input {node.getNamePath()}/{key}.")
        source = port.getConnectedNode()
        if source is None:
            if port.getDefaultGeomPropString() == 'UV0':
                return np.eye(2, 3)
            if not port.hasValueString() or port.getType() not in ('float', 'vector2'):
                raise MaterialXError(f"Expected primary UVs at {port.getNamePath()}.")
            value = port.getValue()
            unit = port.getUnit()
            if unit:
                mx, library = _libraries()
                kind = port.getUnitType()
                if kind != 'distance':
                    raise MaterialXError(f"Unsupported UV unit {unit!r} at {port.getNamePath()}.")
                converter = mx.LinearUnitConverter.create(library.getUnitTypeDef(kind))
                value = converter.convert(value, unit, 'meter')
            result = np.zeros((2, 3))
            result[:, 2] = value if port.getType() == 'float' else tuple(value)
            return result
        path = source.getNamePath()
        if path not in self.uv_cache:
            self.uv_cache[path] = self._uv_node(source)
        return self.uv_cache[path]

    def _uv_node(self, node):
        import numpy as np

        op = node.getCategory()
        if op == 'texcoord' and node.getType() == 'vector2' and self.value(node, 'index') == 0:
            return np.eye(2, 3)
        if op in ('dot', 'constant'):
            return self._uv(node, 'value' if op == 'constant' else 'in')
        if op == 'convert' and node.getType() == 'vector2':
            source = node.getInput('in')
            if source and source.getType() == 'float':
                return self._uv(node, 'in')
        if op == 'switch':
            which = self.value(node, 'which')
            if isinstance(which, int) and 0 <= which < 10:
                return self._uv(node, 'in' + str(which + 1))
        if op in ('add', 'subtract', 'multiply', 'divide'):
            a, b = self._uv(node, 'in1'), self._uv(node, 'in2')
            if op == 'add':
                return a + b
            if op == 'subtract':
                return a - b
            if op == 'multiply' and not a[:, :2].any():
                return b * a[:, 2:]
            if not b[:, :2].any():
                if op == 'multiply':
                    return a * b[:, 2:]
                if b[:, 2].all():
                    return a / b[:, 2:]
        if op == 'rotate2d':
            amount = self.value(node, 'amount')
            if isinstance(amount, (int, float)):
                port = node.getInput('amount')
                if port and port.getUnit():
                    mx, library = _libraries()
                    converter = mx.LinearUnitConverter.create(library.getUnitTypeDef('angle'))
                    amount = converter.convert(amount, port.getUnit(), 'degree')
                # The MaterialX rotate2d implementation is clockwise in UV.
                radians = math.radians(amount)
                c, s = math.cos(radians), math.sin(radians)
                return np.array([[c, s], [-s, c]]) @ self._uv(node, 'in')
        raise MaterialXError(f"Expected affine primary UVs at {node.getNamePath()}.")

    def _image_matrix(self, node):
        import numpy as np

        a = self._uv(node, 'texcoord')
        if not np.isfinite(a).all() or np.linalg.det(a[:, :2]) == 0.:
            raise MaterialXError(f"Invalid or singular UV transform at {node.getNamePath()}.")
        result = np.eye(4)
        result[:2, :2] = a[:, :2]
        result[:2, 3] = a[:, 2]
        # MaterialX samples in lower-left UVs. A loader with upper-left
        # UVs has already flipped V, so undo it before the user's mapping.
        flip = np.eye(4)
        flip[1, 1], flip[1, 3] = -1., 1.
        if self.uv_origin == 'upper_left':
            result = result @ flip
        return flip @ result

    def _filename(self, port):
        """Resolve tokens and uniform filename properties for one geometry."""
        if port.hasInterfaceName():
            port = port.getInterfaceInput()
            if port is None:
                raise MaterialXError("Unresolved image filename interface.")
        source = port.getConnectedNode()
        if source:
            if source.getCategory() != 'geompropvalueuniform' or source.getType() != 'filename':
                raise MaterialXError(f"Unsupported filename graph at {source.getNamePath()}.")
            if self.geometry is None:
                raise MaterialXError("Uniform filename properties require a geometry path.")
            key = self.value(source, 'geomprop')
            port = self.geom_props.get(key) or source.getInput('default')
        if not port or port.getType() != 'filename' or not port.hasValueString():
            raise MaterialXError("Expected a filename property or an explicit filename default.")
        if port.getCategory() == 'input' and port.getConnectedNode():
            raise MaterialXError("Expected a literal MaterialX filename.")
        # The library resolves file prefixes and interface [tokens].
        # Supply <tokens> from the same path and collection selection
        # used for assignments. Element.createStringResolver(geom)
        # handles direct geometry only in MaterialX 1.39.4.
        resolver = port.createStringResolver()
        for name, token in self.tokens.items():
            resolver.setFilenameSubstitution('<' + name + '>', token.getResolvedValueString())
        filename = port.getResolvedValueString(resolver)
        if not filename or re.search(r'<[^<>]+>|\[[\w:]+\]', filename):
            raise MaterialXError(f"Unresolved MaterialX filename token in {filename!r}.")
        path = Path(filename)
        if path.is_absolute():
            return path
        source_uri = port.getActiveSourceUri()
        directory = self.directory
        if source_uri and source_uri != self.source_uri:
            if not self.includes_resolved:
                raise MaterialXError(
                    f"Relative image {path} in an imported scope needs the root MaterialX file.")
            directory = Path(source_uri).parent
        if directory is None:
            raise MaterialXError(f"Relative image {path} requires a source directory.")
        return directory / path

    def image(self, node):
        if node.getType() not in ('color3', 'float', 'vector3'):
            raise MaterialXError(f"Unsupported image output at {node.getNamePath()}.")
        file = node.getInput('file')
        if file is None:
            raise MaterialXError(f"Image {node.getNamePath()} needs a single file.")
        path = self._filename(file)
        if not path.is_file():
            raise MaterialXError(f"Missing image {path}.")
        matrix = self._image_matrix(node)
        u, v = (self.value(node, axis + 'addressmode') for axis in 'uv')
        wrap = {'periodic': 'repeat', 'clamp': 'clamp', 'mirror': 'mirror'}
        filters = {'closest': 'nearest', 'linear': 'bilinear'}
        mode = self.value(node, 'filtertype')
        if u != v or u not in wrap or mode not in filters:
            raise MaterialXError(f"Unsupported image addressing or filtering at {node.getNamePath()}.")
        for port in node.getInputs():
            if port.getName() in ('framerange', 'frameoffset', 'frameendaction'):
                default = node.getNodeDef().getActiveInput(port.getName())
                if port.hasValueString() and port.getValue() == default.getValue():
                    continue
            if port.getName() not in ('file', 'texcoord', 'uaddressmode', 'vaddressmode',
                                      'filtertype', 'default'):
                raise MaterialXError(f"Unsupported image parameter {port.getNamePath()}.")
        space = file.getActiveColorSpace() or node.getActiveColorSpace()
        if space not in _LINEAR + _SRGB:
            raise MaterialXError(f"Unsupported image color space {space!r}.")
        if node.getType() == 'vector3' and space in _SRGB:
            raise MaterialXError(f"Vector images require raw data at {node.getNamePath()}.")
        if space in _SRGB and path.suffix.lower() not in ('.jpg', '.jpeg', '.png'):
            raise MaterialXError("sRGB decoding requires a tagged PNG or JPEG image.")
        # The bitmap field decodes sRGB before bilinear filtering. Keep raw
        # access for linear and non-color data.
        image = {'type': 'bitmap', 'filename': str(path.resolve()),
                 'filter_type': filters[mode], 'wrap_mode': wrap[u],
                 'raw': space not in _SRGB}
        if any(matrix[i, j] != (i == j) for i in range(2) for j in (0, 1, 3)):
            import mitsuba as mi
            image['to_uv'] = mi.ScalarTransform4f(matrix.tolist())
        if node.getType() == 'float':
            return {'type': 'math', 'expr': 'in[0].r', 'in0': image}
        return image

    def normalmap(self, port):
        """Convert the MaterialX normalmap node to encoded tangent-space RGB."""
        node = port.getConnectedNode()
        if not node or node.getCategory() != 'normalmap':
            raise MaterialXError(f"Expected a normalmap node at {port.getNamePath()}.")
        for key in ('normal', 'tangent', 'bitangent'):
            if node.getInput(key):
                raise MaterialXError(f"Custom normalmap {key} at {node.getNamePath()} is unsupported.")
        encoded = self.value(node, 'in')
        scale = node.getInput('scale')
        if scale and scale.getType() == 'vector2':
            if not scale.hasValueString():
                raise MaterialXError(f"Expected a constant vector2 scale at {scale.getNamePath()}.")
            sx, sy = tuple(scale.getValue())
        else:
            sx = sy = self.value(node, 'scale')
        if not isinstance(encoded, dict) and not isinstance(sx, dict):
            if not isinstance(encoded, tuple):
                encoded = (encoded,) * 3
            x, y, z = encoded
            vector = ((2 * x - 1) * sx, (2 * y - 1) * sy, 2 * z - 1)
            length = math.hypot(*vector)
            if not math.isfinite(length):
                raise MaterialXError(f"Invalid tangent normal at {node.getNamePath()}.")
            if length == 0. or not any(encoded):
                return _field((.5, .5, 1.))
            return _field(tuple(.5 + .5 * v / length for v in vector))
        # Match MaterialX's mx_normalmap_vector2. Black texels denote the
        # unperturbed surface. Treat a zero decoded direction the same way
        # to keep the renderer's subsequent normal normalization finite.
        return _expression(
            'tmp[0] = {0} * 2 - 1; '
            'tmp[1] = rgb(tmp[0].r * {1}, tmp[0].g * {2}, tmp[0].b); '
            'tmp[2] = 3 * mean(tmp[1] * tmp[1]); '
            'mean({0} * {0}) == 0 ? rgb(0.5, 0.5, 1) : '
            '(tmp[2] > 0 ? 0.5 + tmp[1] * (0.5 / sqrt(max(tmp[2], 1e-30))) : '
            'rgb(0.5, 0.5, 1))', None, encoded, sx, sy)

    def evaluate(self, node):
        op = node.getCategory()

        def read(key):
            return self.value(node, key)

        def kind(key):
            port = node.getInput(key) or node.getNodeDef().getActiveInput(key)
            return port.getType()

        if op == 'image':
            return self.image(node)
        if op == 'texcoord':
            if node.getType() != 'vector2' or read('index') != 0:
                raise MaterialXError(f"Expected primary UVs at {node.getNamePath()}.")
            # texture_coordinate uses Blender UVs, including its V reversal.
            uv = {'type': 'texture_coordinate', 'channel': 'UV'}
            return (uv if self.uv_origin == 'upper_left' else
                    _expression('rgb({0}.r, 1 - {0}.g, 0)', None, uv))
        if op == 'constant':
            return read('value')
        if op == 'dot':
            return read('in')
        if op == 'convert':
            src = kind('in')
            dst = node.getType()
            if src == dst or (src in ('color3', 'vector3') and dst in ('color3', 'vector3')):
                return read('in')
            if src == 'float' and dst in ('color3', 'vector3', 'vector2'):
                value = read('in')
                if isinstance(value, dict):
                    return (_expression('rgb({0}, {0}, 0)', None, value)
                            if dst == 'vector2' else value)
                return (value,) * (2 if dst == 'vector2' else 3)
            if (src == 'vector2' and dst in ('vector3', 'color3') or
                    dst == 'vector2' and src in ('vector3', 'color3')):
                value = read('in')
                if isinstance(value, dict):
                    return _expression('rgb({0}.r, {0}.g, 0)', None, value)
                return value[:2] if dst == 'vector2' else (*value, 0.)
        if op in ('combine2', 'combine3'):
            return _combine(*(read(f'in{i+1}') for i in range(int(op[-1]))))
        if op in ('rgbtohsv', 'hsvtorgb') and node.getType() == 'color3':
            return _hsv(read('in'), op == 'hsvtorgb')
        if op in _UNARY:
            return _expression(*_UNARY[op], read('in'))
        if op in _BINARY:
            a, b = read('in1'), read('in2')
            if (op in ('divide', 'modulo') and kind('in2') == 'vector2'
                    and (isinstance(a, dict) or isinstance(b, dict))):
                # Keep the unused lane of the RGB field free of 0/0.
                b = (_expression('rgb({0}.r, {0}.g, 1)', None, b)
                     if isinstance(b, dict) else (*b, 1.))
            return _expression(*_BINARY[op], a, b)
        if op == 'remap':
            return _expression('{3} + ({0} - {1}) * ({4} - {3}) / ({2} - {1})',
                               lambda v, a, b, c, d: c + (v - a) * (d - c) / (b - a),
                               read('in'), read('inlow'), read('inhigh'),
                               read('outlow'), read('outhigh'))
        if op == 'mix':
            return _expression('lerp({0}, {1}, {2})', lambda x, y, t: x + t * (y - x),
                               read('bg'), read('fg'), read('mix'))
        if op == 'clamp':
            return _expression('clip({0}, {1}, {2})', lambda x, a, b: min(b, max(a, x)),
                               read('in'), read('low'), read('high'))
        if op == 'invert':
            return _expression('{0} - {1}', operator.sub, read('amount'), read('in'))
        if op == 'luminance' and node.getType() == 'color3':
            gray = _dot(read('in'), read('lumacoeffs'), 3)
            return gray if isinstance(gray, dict) else (gray,) * 3
        if op == 'dotproduct' and kind('in1') in ('vector2', 'vector3'):
            return _dot(read('in1'), read('in2'), int(kind('in1')[-1]))
        if op == 'magnitude' and kind('in') in ('vector2', 'vector3'):
            value = read('in')
            return _expression(*_UNARY['sqrt'], _dot(value, value, int(kind('in')[-1])))
        if op == 'extract':
            size = {'color3': 3, 'vector3': 3, 'vector2': 2}.get(kind('in'), 0)
            index = read('index')
            if isinstance(index, int) and 0 <= index < size:
                return _component(read('in'), index)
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


def _distance_in_meters(shader, name, depth):
    """Resolve a uniform distance without guessing units inside expressions."""
    if not isinstance(depth, (int, float)) or not math.isfinite(depth) or depth <= 0.:
        raise MaterialXError(f'OpenPBR {name} must be a positive constant.')
    port = shader.getInput(name)
    unit = None
    while port:
        if port.hasInterfaceName():
            port = port.getInterfaceInput()
            continue
        if port.getUnit():
            if port.getUnitType() != 'distance' or (unit and unit != port.getUnit()):
                raise MaterialXError(f'OpenPBR {name} needs one distance unit.')
            unit = port.getUnit()
        node = port.getConnectedNode()
        if not node:
            break
        key = {'constant': 'value', 'dot': 'in'}.get(node.getCategory())
        if key is None:
            raise MaterialXError(f'OpenPBR {name} needs a literal distance '
                                 'or a constant node with an unambiguous unit.')
        port = node.getInput(key)
    # OpenPBR 1.1 Parameter conventions use cm for unspecified distances.
    # MaterialX supplies the registered conversion to SI for explicit units.
    if not unit:
        return depth * .01
    mx, library = _libraries()
    try:
        converter = mx.LinearUnitConverter.create(library.getUnitTypeDef('distance'))
        return converter.convert(depth, unit, 'meter')
    except (RuntimeError, ValueError, LookupError) as exc:
        raise MaterialXError(f'Unsupported {name} unit {unit!r}.') from exc


def _apply_transmission_volume(result, shader, value, scene_units_per_meter, reconstruct):
    depth = value('transmission_depth')
    if not depth:
        return
    if scene_units_per_meter is None:
        raise MaterialXError('OpenPBR transmission_depth needs scene_units_per_meter '
                             'and a closed boundary with volumetric transport.')
    if not value('transmission_weight') or value('base_metalness') == 1.:
        return
    if value('geometry_opacity') != 1.:
        raise MaterialXError('OpenPBR transmission_depth requires geometry_opacity=1 '
                             'on the entire boundary.')
    from .openpbr_volume import spectral_absorption_medium, transmission_medium
    distance = _distance_in_meters(shader, 'transmission_depth', depth) * scene_units_per_meter
    color, scatter = value('transmission_color'), value('transmission_scatter')
    if reconstruct and scatter != (0., 0., 0.):
        raise MaterialXError('Spectral MaterialX transmission requires zero transmission_scatter.')
    try:
        if reconstruct:
            medium = spectral_absorption_medium(distance, color)
        else:
            medium = transmission_medium(distance, color, scatter,
                                         value('transmission_scatter_anisotropy'))
    except ValueError as exc:
        raise MaterialXError(str(exc)) from exc
    # At positive depth both interfaces transmit without an extra color
    # factor. Absorption and scattering happen only along the interior path.
    result['bsdf']['transmission_color'] = 1.
    if medium:
        result['interior'] = medium


def _apply_subsurface(result, shader, value, scene_units_per_meter):
    if scene_units_per_meter is None:
        raise MaterialXError('OpenPBR subsurface_radius needs scene_units_per_meter '
                             'and a closed boundary with volumetric transport.')
    # One homogeneous interior cannot choose a different volume per
    # scattering event. Refuse mixed slabs and partially open boundaries.
    for key, expected in [('subsurface_weight', 1.), ('geometry_opacity', 1.),
                          ('transmission_weight', 0.), ('base_metalness', 0.),
                          ('coat_weight', 0.), ('fuzz_weight', 0.)]:
        if value(key) != expected:
            raise MaterialXError(f'OpenPBR bulk subsurface requires {key}={expected:g}.')
    from .openpbr_volume import subsurface_medium
    radius_m = _distance_in_meters(shader, 'subsurface_radius', value('subsurface_radius'))
    try:
        result['interior'] = subsurface_medium(
            radius_m * scene_units_per_meter, value('subsurface_radius_scale'),
            value('subsurface_color'), value('subsurface_scatter_anisotropy'))
    except ValueError as exc:
        raise MaterialXError(str(exc)) from exc
    # The existing GGX dielectric handles the two directions of travel,
    # including Fresnel, IOR modulation and internal reflection. There is
    # no additional diffuse BSDF or transmission tint at either crossing.
    result['bsdf'].update(transmission_weight=1., transmission_color=1.)


def _thin_window(params, value, reconstruct):
    """Lower the smooth OpenPBR window directly to Mitsuba's thin dielectric.

    Adobe openpbr_lobe_utils.h::openpbr_thin_wall_fresnel and Mitsuba
    thindielectric.cpp use the same 2F/(1+F) sum of internal reflections.
    Tinted windows also need the spec's absorption factor on every pass.
    Thin walls have no optical interior, so depth and scatter are inert.
    """
    for key, expected in (('transmission_weight', 1.), ('specular_roughness', 0.),
                          ('base_metalness', 0.), ('subsurface_weight', 0.),
                          ('geometry_opacity', 1.)):
        if value(key) != expected:
            raise MaterialXError(f'geometry_thin_walled windows require {key}={expected}.')
    if 'geometry_normalmap' in params or 'geometry_coat_normalmap' in params:
        raise MaterialXError('geometry_thin_walled windows require unmapped normals.')
    eta = params.get('specular_ior', 1.5)
    weight = params.get('specular_weight', 1.)
    if (isinstance(eta, dict) or isinstance(weight, dict)
            or not math.isfinite(weight) or weight < 0.):
        raise MaterialXError('geometry_thin_walled windows require a constant specular_ior '
                             'and nonnegative constant specular_weight.')

    # openpbr_apply_specular_weight_to_ior, external medium = air at 1.
    amplitude = math.sqrt(min(.9999, ((eta - 1.) / (eta + 1.))**2 * weight))
    absolute = (1. + amplitude) / (1. - amplitude)
    effective = 1. / absolute if eta < 1. else absolute

    def tint(key):
        rgb = value(key)
        if isinstance(rgb, tuple) and not all(math.isfinite(c) for c in rgb):
            raise MaterialXError(f'Nonfinite geometry_thin_walled window tint {key}.')
        field = _field(_expression('clip({0}, 0, 1)', lambda c: min(1., max(0., c)), rgb))
        return _reconstruct_color(field) if reconstruct else field

    reflection = tint('specular_color')
    transmission = tint('transmission_color')
    if transmission != {'type': 'rgb', 'value': [1., 1., 1.]}:
        transmission = {'type': 'openpbr_window_filter', 'ior': effective,
                        'normal_transmittance': transmission}
        reflection = {**transmission, 'specular_color': reflection}
    return {'type': 'thindielectric', 'ext_ior': 1., 'int_ior': effective,
            'specular_reflectance': reflection, 'specular_transmittance': transmission}


def _opaque_film_surface(shader, value):
    """Lower the entire selected OpenPBR surface to the explicit film BSDF."""
    definition = shader.getNodeDef()
    if definition.getVersionString() != '1.1.2':
        raise MaterialXError('The opaque film profile requires OpenPBR 1.1.2.')
    names = {port.getName() for port in shader.getInputs()}
    known_inputs = {port.getName() for port in definition.getActiveInputs()}
    if unknown := (names - known_inputs):
        raise MaterialXError(f'Unknown opaque film input {sorted(unknown)[0]!r}.')
    directions = ('geometry_normal', 'geometry_coat_normal',
                  'geometry_tangent', 'geometry_coat_tangent')
    for name in directions:
        if name in names:
            raise MaterialXError(f'Opaque film cannot override {name!r}.')

    inactive = ('base_metalness', 'base_diffuse_roughness',
                'specular_roughness_anisotropy', 'transmission_weight',
                'transmission_depth', 'transmission_dispersion_scale',
                'subsurface_weight', 'coat_weight', 'fuzz_weight', 'emission_luminance')
    for name, expected in (*((name, 0.) for name in inactive),
                           ('geometry_opacity', 1.), ('geometry_thin_walled', False)):
        if value(name) != expected:
            raise MaterialXError(f'Opaque film requires {name}={expected!s}.')

    def literal(name):
        port = shader.getInput(name)
        if port is not None and (port.getConnectedNode() or port.hasNodeGraphString()
                                 or port.hasInterfaceName() or port.getUnit()
                                 or port.getAttribute('unittype')):
            raise MaterialXError(f'Opaque film {name} needs an untagged literal.')
        return value(name)

    params = {'type': 'materialx_opaque_film'}
    ranges = (('specular_roughness', .05, 1.), ('specular_ior', 1.05, 3.),
              ('specular_weight', .01, 1.), ('base_weight', 0., 1.),
              ('thin_film_ior', 1., 3.), ('thin_film_thickness', 1.e-6, 5.))
    for name, lo, hi in ranges:
        scalar = literal(name)
        if not isinstance(scalar, (int, float)) or not lo <= scalar <= hi:
            raise MaterialXError(f'Opaque film {name} must be in [{lo:g}, {hi:g}].')
        params[name] = scalar
    for name in ('base_color', 'specular_color'):
        color = literal(name)
        if (not isinstance(color, tuple) or len(color) != 3
                or not all(0. <= channel <= 1. for channel in color)):
            raise MaterialXError(f'Opaque film {name} must be literal RGB in [0, 1].')
        params[name] = _field(color)
    coverage = value('thin_film_weight')
    if not isinstance(coverage, dict) and not 0. <= coverage <= 1.:
        raise MaterialXError('Opaque film thin_film_weight must be in [0, 1].')
    params['thin_film_weight'] = coverage
    return {'bsdf': params}


def load_materialx(source, material=None, *, geometry=None, look=None,
                   translate_standard_surface=False,
                   layer_model='openpbr', luminance_scale=None, directory=None,
                   uv_origin='lower_left', scene_units_per_meter=None,
                   subsurface_model=None, opaque_film=False,
                   reconstruct_rgb_spectra=False):
    """Return shape properties for a MaterialX document or file.

    The default accepts the paired OpenPBR RGB surface subset. In an
    unpolarized spectral variant, or when writing spectral XML from RGB
    with ``reconstruct_rgb_spectra=True``, reconstruct linear RGB graphs
    at their color sockets. IOR stays nondispersive. RGB light graphs
    use the D65 convention. No inverse can recover measured spectra.
    Pure absorption applies the Beer–Lambert logarithm to reconstructed
    transmittance. Scattering and bulk subsurface models need additional
    spectral data.
    Select
    ``layer_model='openpbr_coat'`` for albedo-scaled opaque coat and fuzz, or
    ``layer_model='cycles'`` for Cycles coat/fuzz attenuation. Emission below
    unmapped fuzz or a Cycles coat is view dependent. Meshes from Blender
    supply a smooth-normal attribute. Standalone shapes use face normals.
    Native OpenPBR coat and mapped normals still reject emission. Smooth
    uncoated, fully transmitting thin sheets use Mitsuba thindielectric
    with straight-through null transmission and no interior. The optional
    Standard Surface translation uses MaterialX's own approximate translation
    graph and is never automatic. Emissive graphs require an explicit scene
    radiance per nit. Bulk surfaces emit outwards, thin sheets emit on
    both sides. Their presence scales
    emission by the same unit-interval opacity used by the BSDF. Relative
    files resolve against the document that declared them. The optional
    directory overrides the primary document's asset directory. Pass the
    root file path for imported scopes with relative image references.
    For full-weight bulk subsurface scattering explicitly select
    ``subsurface_model='van_de_hulst'``. For either bulk interior
    set ``scene_units_per_meter`` and
    attach the entire returned dictionary to a closed, outward-facing
    shape in a volpath scene. Untagged OpenPBR distances are centimeters.
    By default UVs follow the MaterialX lower-left
    convention. Select ``uv_origin='upper_left'`` for geometry loaders that
    already flip V. Select a surface by material name or by a geometry path
    in a single look. Geometry selection resolves material assignments only,
    including inherited assignments and collections. Named looks apply
    ordered overrides. Variants and layered assignments are refused.
    Select ``opaque_film=True`` only with an unpolarized JIT RGB film plugin
    and geometry whose shading and geometric normals coincide. The profile
    accepts a typed opaque isotropic OpenPBR 1.1.2 surface with literal film
    depth and IOR, literal base and specular inputs, and textureable coverage.
    The caller keeps responsibility for
    geometry, visibility and rendering properties. Documents stay unchanged.
    """
    import mitsuba as mi
    # A document can be converted under a different variant than the
    # eventual scene. The BSDF validates the actual transport at load time.
    reconstruct = reconstruct_rgb_spectra or (
        getattr(mi, 'is_spectral', False) and not mi.is_polarized)
    if reconstruct and opaque_film:
        raise MaterialXError('Opaque film requires unpolarized RGB.')
    if scene_units_per_meter is not None and (
            not isinstance(scene_units_per_meter, (int, float)) or
            not math.isfinite(scene_units_per_meter) or scene_units_per_meter <= 0.):
        raise MaterialXError('scene_units_per_meter must be finite and positive.')
    doc, shader, root = _shader(source, material, translate_standard_surface,
                                geometry=geometry, look=look)
    mx, _ = _libraries()
    infos = []
    if geometry is not None:
        infos = [i for i in doc.getGeomInfos() if _matches_geometry(mx, i, geometry)]
    graph = _Graph(Path(directory) if directory is not None else root, uv_origin,
                   source_uri=doc.getSourceUri(), includes_resolved=not isinstance(source, mx.Document),
                   geometry=geometry, geom_infos=infos)
    names = {p.getName() for p in shader.getInputs()}

    def value(key):
        return graph.value(shader, key)

    if opaque_film:
        if (translate_standard_surface or layer_model != 'openpbr'
                or subsurface_model is not None or luminance_scale is not None
                or scene_units_per_meter is not None):
            raise MaterialXError('Opaque film requires direct OpenPBR without optional '
                                 'layer, interior or emission models.')
        return _opaque_film_surface(shader, value)

    if layer_model not in ('openpbr', 'openpbr_coat', 'cycles'):
        raise MaterialXError("layer_model must be 'openpbr', 'openpbr_coat' or 'cycles'.")
    if subsurface_model not in (None, 'van_de_hulst'):
        raise MaterialXError("subsurface_model must be None or 'van_de_hulst'.")
    subsurface = value('subsurface_weight')
    thin = value('geometry_thin_walled')
    if not isinstance(thin, bool):
        raise MaterialXError('geometry_thin_walled must be a constant boolean.')
    if subsurface and not thin and subsurface_model is None:
        raise MaterialXError("Active 'subsurface_weight' requires subsurface_model='van_de_hulst'.")
    coverage = value('thin_film_weight')
    if not isinstance(coverage, dict) and not 0. <= coverage <= 1.:
        raise MaterialXError("OpenPBR thin_film_weight must be in [0, 1].")
    # MaterialX's covered and bare branches coincide at exactly zero film
    # thickness. Only eliminate them when the graph folds to that scalar.
    if coverage and value('thin_film_thickness') != 0.:
        raise MaterialXError("Unsupported active OpenPBR input 'thin_film_weight'.")
    if value('transmission_dispersion_scale'):
        raise MaterialXError("Unsupported active OpenPBR input 'transmission_dispersion_scale'.")
    for key in ('geometry_tangent', 'geometry_coat_tangent'):
        if key in names:
            raise MaterialXError(f"Unsupported OpenPBR direction input {key!r}.")
    coat, fuzz = value('coat_weight'), value('fuzz_weight')
    layered = coat or fuzz
    if thin and layered:
        raise MaterialXError('geometry_thin_walled requires uncoated sheets without fuzz.')
    if layered and layer_model == 'openpbr':
        layer = 'Fuzz' if fuzz else 'Coat'
        raise MaterialXError(f"{layer} requires layer_model='openpbr_coat' or 'cycles'.")
    if layered and layer_model == 'openpbr_coat':
        if value('transmission_weight'):
            raise MaterialXError("openpbr_coat requires an opaque substrate.")
    params = {'type': 'open_pbr_surface'}
    if coat and layer_model == 'openpbr_coat':
        coat_ior = value('coat_ior')
        if not isinstance(coat_ior, (int, float)) or not math.isfinite(coat_ior) or coat_ior < 1.:
            raise MaterialXError("openpbr_coat requires a constant coat_ior >= 1.")
        for name in ('coat_roughness_anisotropy', 'coat_darkening'):
            if name in names:
                params[name] = _field(value(name))
    elif coat:
        if value('coat_roughness_anisotropy'):
            raise MaterialXError("coat_roughness_anisotropy requires layer_model='openpbr_coat'.")
        if value('coat_darkening') != 1:
            raise MaterialXError("Custom coat_darkening requires layer_model='openpbr_coat'.")
    for key in ('geometry_normal', 'geometry_coat_normal'):
        if key in names:
            params[key + 'map'] = graph.normalmap(shader.getInput(key))
    if layered:
        params['layer_model'] = layer_model
    for name in _SURFACE:
        if name in names:
            params[name] = _field(value(name))
    eta = params.get('specular_ior', 1.5)
    if eta == 0. and params.get('specular_weight') == 0.:
        # MaterialX 1.39.4 standard_surface_velvet sets both to zero.
        # Zero weight gives an exactly matched interface for any IOR.
        params['specular_ior'] = 1.
    elif not isinstance(eta, dict) and (not math.isfinite(eta) or eta <= 0.):
        raise MaterialXError("OpenPBR specular_ior must be finite and positive.")
    result = {'bsdf': params}
    if thin and value('transmission_weight'):
        # A clear window lowers to a built-in dielectric that would
        # otherwise bypass the OpenPBR plugin's polarization guard.
        if getattr(mi, 'is_polarized', False):
            raise MaterialXError('MaterialX thin windows require unpolarized transport.')
        result['bsdf'] = _thin_window(params, value, reconstruct)
    elif thin:
        # Radius and radius_scale have no effect for an infinitesimal sheet.
        params['geometry_thin_walled'] = True
        if subsurface:
            for key in ('subsurface_weight', 'subsurface_color', 'subsurface_scatter_anisotropy'):
                params[key] = _field(value(key))
    elif subsurface:
        if reconstruct:
            raise MaterialXError('Spectral bulk subsurface requires spectral mean free paths.')
        _apply_subsurface(result, shader, value, scene_units_per_meter)
    else:
        _apply_transmission_volume(result, shader, value, scene_units_per_meter, reconstruct)
    if reconstruct and result['bsdf'] is params:
        for key in ('base_color', 'specular_color', 'transmission_color',
                    'coat_color', 'fuzz_color', 'subsurface_color'):
            if key in params:
                params[key] = _reconstruct_color(params[key])
    intensity = _emissive('emission_luminance', value('emission_luminance'))
    if intensity:
        if layered and ((coat and layer_model != 'cycles')
                        or 'geometry_normalmap' in params or 'geometry_coat_normalmap' in params):
            raise MaterialXError("Directional attenuation of emission through native OpenPBR "
                                 "coat or mapped layer normals is unsupported.")
        if luminance_scale is None or not math.isfinite(luminance_scale) or luminance_scale <= 0:
            raise MaterialXError("Emissive OpenPBR requires a positive luminance_scale.")
        emission = _emissive('emission_color', value('emission_color'))
        opacity = _expression('clip({0}, 0, 1)', lambda x: min(1., max(0., x)),
                              value('geometry_opacity'))
        for factor in (intensity, luminance_scale, opacity):
            emission = _expression(*_BINARY['multiply'], emission, factor)
        # Adobe OpenPBR 1.1.1 openpbr_compute_emission() suppresses light
        # leaving a bulk surface towards the interior. Sheets emit on both sides.
        radiance = _field(emission)
        if reconstruct:
            radiance = _reconstruct_color(radiance, radiance=True)
        if layered:
            radiance = {'type': 'blender_layered_emission', 'radiance': radiance}
            if coat:
                radiance.update(clearcoat=params['coat_weight'],
                                clearcoat_roughness=params.get('coat_roughness', 0.),
                                clearcoat_ior=params.get('coat_ior', 1.6),
                                clearcoat_tint=params.get('coat_color', 1.))
            if fuzz:
                radiance.update(sheen=params['fuzz_weight'],
                                sheen_roughness=params.get('fuzz_roughness', .5))
                if layer_model == 'openpbr_coat':
                    radiance['openpbr_fuzz'] = True
                else:
                    radiance['sheen_tint'] = params.get('fuzz_color', 1.)
        result['emitter'] = {'type': 'area', 'twosided': thin, 'radiance': radiance}
    return result
