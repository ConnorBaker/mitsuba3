"""Convert the Blender 5.3.1 table. Run with the path to scene/shader.tables."""

import hashlib
from pathlib import Path
import re
import sys

import numpy as np


if __name__ == '__main__':
    source = Path(sys.argv[1]).read_text(encoding='utf-8')
    values = source.split('table_sheen_ltc[3072] = {', 1)[1].split('};', 1)[0]
    data = np.array(re.findall(r'(-?\d+\.\d+)f', values), dtype='<f4').reshape(3, 32, 32)
    if hashlib.sha256(data.tobytes()).hexdigest() != (
            '19f46aaefcff2066fd1725daa76782dd7944d69c260184e5ca8b35a39053c798'):
        raise ValueError("Unexpected Cycles sheen data.")
    np.save(Path(__file__).with_name("sheen_ltc.npy"), data, allow_pickle=False)
