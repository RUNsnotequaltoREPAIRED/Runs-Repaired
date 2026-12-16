import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/c6333d6d577b486a48cd4ec4591f187187d49f6c.p', 'rb'))

# Sanitize the `rate` argument so it is a valid float between 0 and 1.
if 'rate' in data:
    rate = data['rate']
    if isinstance(rate, (list, tuple, np.ndarray)):
        rate = rate[0] if len(rate) > 0 else 0.5
    try:
        rate = float(rate)
    except (TypeError, ValueError):
        rate = 0.5
    if not (0.0 <= rate <= 1.0):
        rate = 0.5
    data['rate'] = rate
else:
    data['rate'] = 0.5

tensorflow.keras.layers.SpatialDropout1D(**data)