from .util import traverse, SceneParameters, render, cornell_box, variant_context, scoped_set_variant
from . import chi2
from . import ad
from . import math_py
from . import plugins
from . import testing
from . import tensor_io

# The Blender exporter can keep per-corner Fields on mesh lights when
# the endpoint supplies both the primitive index and the sampled shape.
AREA_MESH_ATTRIBUTES = True

# Optional Blender UV seam policy on the displace shape.
DISPLACE_FIRST_CORNER_HEIGHT = True
