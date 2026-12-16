import pickle
import numpy as np
import tensorflow

path = 'tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AlphaDropout/a69f8ff566ee46c556d8a790dc86539f92be28bb.p'
data = pickle.load(open(path, 'rb'))

if not isinstance(data, dict):
    data = {'rate': data}

# Keep only valid AlphaDropout arguments (drop invalid ones like a bad 'dtype')
valid_keys = {'rate', 'noise_shape', 'seed'}
kwargs = {k: v for k, v in data.items() if k in valid_keys}

# Sanitize 'rate' into a valid float in [0, 1]
try:
    rate = float(np.asarray(kwargs.get('rate', 0.5), dtype=np.float64).max())
except Exception:
    rate = 0.5
rate = min(max(rate, 0.0), 1.0)
kwargs['rate'] = rate

# Sanitize 'seed' into a valid int
if 'seed' in kwargs:
    try:
        kwargs['seed'] = int(np.asarray(kwargs['seed']).ravel()[0]) % (2 ** 31 - 1)
    except Exception:
        kwargs.pop('seed', None)

# Sanitize 'noise_shape' into a flat tuple of ints
if 'noise_shape' in kwargs:
    try:
        kwargs['noise_shape'] = tuple(int(x) for x in np.asarray(kwargs['noise_shape']).ravel())
    except Exception:
        kwargs.pop('noise_shape', None)

try:
    tensorflow.keras.layers.AlphaDropout(**kwargs)
except Exception:
    tensorflow.keras.layers.AlphaDropout(rate=kwargs['rate'])