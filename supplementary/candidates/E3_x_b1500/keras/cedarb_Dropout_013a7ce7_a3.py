import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/013a7ce7b5aa1717151db7200266594f26f0b4e0.p', 'rb'))

# Sanitize the 'rate' argument so it is a valid float between 0 and 1
if 'rate' in data:
    rate = data['rate']
    if isinstance(rate, (list, tuple, np.ndarray)):
        flat = list(np.ravel(rate))
        rate = flat[0] if len(flat) > 0 else 0.5
    try:
        rate = float(rate)
    except (TypeError, ValueError):
        rate = 0.5
    if np.isnan(rate) or np.isinf(rate):
        rate = 0.5
    rate = min(max(rate, 0.0), 1.0)
    data['rate'] = rate

tensorflow.keras.layers.Dropout(**data)