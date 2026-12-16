import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/1e3ef7338dba8022cc828c18c2cf042ba3b94ddd.p', 'rb'))


def _sanitize(value):
    if isinstance(value, np.ndarray):
        if value.size == 0:
            return 0.0
        return value.ravel()[0]
    if isinstance(value, (list, tuple)):
        if len(value) == 1:
            return _sanitize(value[0])
        return [_sanitize(v) for v in value]
    if isinstance(value, dict):
        return {k: _sanitize(v) for k, v in value.items()}
    return value


data = _sanitize(data)

if 'rate' in data:
    data['rate'] = float(np.clip(float(data['rate']), 0.0, 1.0))

tensorflow.keras.layers.SpatialDropout1D(**data)