import pickle
import numpy as np
import tensorflow

path = 'tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Layer/40a7a4297a82a1a1914e062becd6959483a19442.p'
data = pickle.load(open(path, 'rb'))


def _to_shape(value):
    if isinstance(value, (list, tuple)):
        try:
            return tuple(int(d) for d in value)
        except (TypeError, ValueError):
            return None
    if isinstance(value, (int, np.integer)):
        return (int(value),)
    return None


clean = {}
if isinstance(data, dict):
    for key, value in data.items():
        if key == 'name':
            if isinstance(value, str):
                clean['name'] = value
        elif key == 'trainable':
            clean['trainable'] = bool(value)
        elif key == 'dynamic':
            clean['dynamic'] = bool(value)
        elif key == 'dtype':
            if value is None:
                clean['dtype'] = None
            else:
                try:
                    tensorflow.dtypes.as_dtype(value)
                    clean['dtype'] = value
                except (TypeError, ValueError):
                    pass
        elif key in ('batch_input_shape', 'input_shape', 'input_dim'):
            shape = _to_shape(value)
            if shape is not None:
                clean['batch_input_shape'] = shape

try:
    tensorflow.keras.layers.Layer(**clean)
except Exception:
    tensorflow.keras.layers.Layer()