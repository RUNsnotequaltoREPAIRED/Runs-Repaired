import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/7a14b35137a02e03f86f04a7d722661eb251d802.p', 'rb'))

# Sanitize the `rate` argument: it may be stored as a list/array
if 'rate' in data:
    rate = data['rate']
    if isinstance(rate, (list, tuple, np.ndarray)):
        if len(rate) > 0:
            rate = float(np.asarray(rate).ravel()[0])
        else:
            rate = 0.5
    else:
        rate = float(rate)
    if not (0.0 <= rate < 1.0):
        rate = 0.5
    data['rate'] = rate

tensorflow.keras.layers.SpatialDropout1D(**data)