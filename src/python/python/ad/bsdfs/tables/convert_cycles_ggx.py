"""Extract Blender 5.3.1's Apache-2.0 GGX and thin-film tables without resampling.

Run with the path to intern/cycles/scene/shader.tables. The source hash
also pins the Blender version and its endpoint and axis conventions.
"""

import hashlib
from pathlib import Path
import re
import sys

import numpy as np


SOURCE_SHA256 = '74c315f8bae331c26d0fdaa85c4527d5203175732fc1d81dca101868c499b339'
DIMENSIONS = {
    'ggx_E': 2, 'ggx_Eavg': 1,
    'ggx_glass_E': 3, 'ggx_glass_Eavg': 2,
    'ggx_glass_inv_E': 3, 'ggx_glass_inv_Eavg': 2,
    'ggx_gen_schlick_ior_s': 3,
}


def extract(path):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != SOURCE_SHA256:
        raise ValueError('Expected scene/shader.tables from the Blender 5.3.1 release.')
    text = raw.decode('utf-8')
    for name, axes in DIMENSIONS.items():
        table = text.split(f'table_{name}[{32 ** axes}] = {{', 1)[1].split('};', 1)[0]
        data = np.array(re.findall(r'(-?\d+\.\d+)f', table), dtype='<f4').reshape((32,) * axes)
        if not np.isfinite(data).all():
            raise ValueError(f'Non-finite values in {name}')
        yield name, data
    table = text.split('table_thin_film_cmf[512][6] = {', 1)[1].split('};', 1)[0]
    data = np.array(re.findall(r'(-?\d+\.\d+e[+-]\d+)f', table), dtype='<f4').reshape(512, 6)
    if not np.isfinite(data).all():
        raise ValueError('Non-finite values in thin_film_cmf')
    yield 'thin_film_cmf', data


if __name__ == '__main__':
    for name, data in extract(sys.argv[1]):
        np.save(Path(__file__).with_name('cycles53_' + name + '.npy'), data, allow_pickle=False)
        print(name, data.shape, float(data.min()), float(data.max()),
              hashlib.sha256(data.tobytes()).hexdigest())
