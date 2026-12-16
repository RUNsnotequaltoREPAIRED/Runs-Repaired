import pickle
import numpy as np
import tensorflow

path = './tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/dcb2da61b0dc29154127121915446469f0ff60c5.p'
data = pickle.load(open(path, 'rb'))


def _to_scalar_rate(value):
    if isinstance(value, (np.ndarray, list, tuple)):
        arr = np.asarray(value, dtype=float).ravel()
        value = arr[0] if arr.size > 0 else 0.0
    value = float(value)
    if value < 0.0:
        value = 0.0
    if value > 1.0:
        value = 1.0
    return value


if isinstance(data, dict):
    if 'rate' in data:
        data['rate'] = _to_scalar_rate(data['rate'])
    layer = tensorflow.keras.layers.SpatialDropout1D(**data)
else:
    args = list(data) if isinstance(data, (list, tuple)) else [data]
    if args:
        args[0] = _to_scalar_rate(args[0])
    layer = tensorflow.keras.layers.SpatialDropout1D(*args)