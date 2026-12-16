import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/a59e594ad2e5501af5fdd85721c2cc3e53bde044.p', 'rb'))

def _normalize(value):
    if isinstance(value, np.ndarray):
        if value.size == 1:
            value = value.reshape(-1)[0]
        else:
            return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value

normalized = {k: _normalize(v) for k, v in data.items() if k != 'rate'}
if 'rate' in data:
    rate = data['rate']
    if isinstance(rate, np.ndarray):
        rate = rate.reshape(-1)[0]
    if isinstance(rate, (list, tuple)):
        rate = rate[0]
    normalized['rate'] = float(rate)

tensorflow.keras.layers.SpatialDropout1D(**normalized)