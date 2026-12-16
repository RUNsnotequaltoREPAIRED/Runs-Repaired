```python
import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/a59e594ad2e5501af5fdd85721c2cc3e53bde044.p', 'rb'))


def _scalarize(v):
    if isinstance(v, np.ndarray):
        flat = np.asarray(v).reshape(-1)
        v = flat[0] if flat.size else 0
    if isinstance(v, np.generic):
        v = v.item()
    return v


cleaned = {}
for key, value in data.items():
    value = _scalarize(value)
    if key == 'rate':
        value = float(value)
        if value < 0.0:
            value = 0.0
        elif value