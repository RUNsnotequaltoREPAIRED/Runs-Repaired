```python
import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout3D/0d47a37b2cd950ab3d99c790ec9ef7fbcdf37ec7.p', 'rb'))


def to_scalar(value):
    if isinstance(value, np.ndarray):
        flat = value.flatten()
        if flat.size == 0:
            return 0.5
        item = flat[0]
        return item.item() if isinstance(item, np.generic) else item
    if isinstance(value, (list, tuple)):
        if len(value) == 0:
            return 0.5
        return to_scalar(value[0])
    if isinstance(value, np.generic):
        return value.item()
    return value


if isinstance(data, dict):
    sanitized = {}
    for k, v in data.items():
        v = to_scalar(v)
        if k == 'rate':
            try:
                v = float(v)
                if not 0.0 <= v <= 1.0:
                    v = min(max(v, 0.0