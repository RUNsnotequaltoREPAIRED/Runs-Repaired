import pickle
import numpy as np
import tensorflow as tf

path = 'tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AlphaDropout/ec02c74e85308ab49fe0c9fd8fc311bbd480ee6e.p'
data = pickle.load(open(path, 'rb'))

if not isinstance(data, dict):
    data = {'rate': data}


def to_scalar(value):
    if isinstance(value, np.ndarray):
        flat = value.ravel()
        if flat.size == 0:
            return None
        value = flat[0]
    if isinstance(value, np.generic):
        value = value.item()
    return value


rate = to_scalar(data.get('rate', 0.5))
if rate is None:
    rate = 0.5
try:
    rate = float(rate)
except (TypeError, ValueError):
    rate = 0.5
rate = min(max(rate, 0.0), 1.0)

kwargs = {'rate': rate}

seed_value = to_scalar(data.get('seed'))
if seed_value is not None:
    try:
        kwargs['seed'] = int(seed_value)
    except (TypeError, ValueError):
        pass

noise_shape = data.get('noise_shape')
if noise_shape is not None:
    try:
        kwargs['noise_shape'] = tuple(int(d) for d in np.ravel(np.asarray(noise_shape)))
    except (TypeError, ValueError):
        pass

name = data.get('name')
if isinstance(name, str):
    kwargs['name'] = name

layer = tf.keras.layers.AlphaDropout(**kwargs)
print('AlphaDropout created successfully:', layer)