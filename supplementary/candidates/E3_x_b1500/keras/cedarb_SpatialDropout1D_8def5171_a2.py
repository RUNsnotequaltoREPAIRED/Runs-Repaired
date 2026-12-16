import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/8def51717971e4f9db84fd64c936ce79ccbf9967.p', 'rb'))


def _to_scalar(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        if value.size == 0:
            return 0.0
        return value.item() if value.ndim == 0 else value.ravel()[0].item()
    if isinstance(value, (list, tuple)):
        if len(value) == 0:
            return None
        return _to_scalar(value[0])
    return value


for key in list(data.keys()):
    if key in ('rate', 'seed'):
        data[key] = _to_scalar(data[key])

tensorflow.keras.layers.SpatialDropout1D(**data)