import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout2D/92f1a8ccbf218d7b16252dbb329fa4c9f750aa2e.p', 'rb'))


def _to_scalar(value):
    if isinstance(value, np.ndarray):
        flat = value.reshape(-1)
        if flat.size == 0:
            return None
        value = flat[0]
    if isinstance(value, np.generic):
        value = value.item()
    return value


for key in list(data.keys()):
    data[key] = _to_scalar(data[key])

rate = data.get('rate')
try:
    rate = float(rate)
except (TypeError, ValueError):
    rate = 0.0
if np.isnan(rate):
    rate = 0.0
if rate < 0.0:
    rate = 0.0
if rate > 1.0:
    rate = 1.0
data['rate'] = rate

tensorflow.keras.layers.SpatialDropout2D(**data)