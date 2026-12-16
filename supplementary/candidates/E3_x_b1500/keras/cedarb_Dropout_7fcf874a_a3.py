import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/7fcf874a9eb29cf8dd930aad96366fdcccfba1cf.p', 'rb'))

# Sanitize the 'rate' argument: Dropout requires a float in [0, 1]
rate = data.get('rate', 0.5)
if isinstance(rate, (list, tuple, np.ndarray)):
    rate = rate[0] if len(rate) > 0 else 0.5
try:
    rate = float(rate)
except (TypeError, ValueError):
    rate = 0.5
if not (np.isfinite(rate) and 0.0 <= rate <= 1.0):
    rate = 0.5
data['rate'] = rate

# Sanitize 'seed' if present: must be a non-negative int or None
if 'seed' in data and data['seed'] is not None:
    try:
        seed = int(data['seed'])
        if seed < 0:
            raise ValueError
        data['seed'] = seed
    except (TypeError, ValueError):
        data['seed'] = None

tensorflow.keras.layers.Dropout(**data)