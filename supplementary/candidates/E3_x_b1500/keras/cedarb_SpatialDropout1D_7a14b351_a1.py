import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/7a14b35137a02e03f86f04a7d722661eb251d802.p', 'rb'))

# Sanitize the 'rate' argument: must be a float between 0 and 1
if 'rate' in data:
    rate = data['rate']
    if isinstance(rate, (list, tuple, np.ndarray)):
        rate = float(rate[0]) if len(rate) > 0 else 0.5
    if not isinstance(rate, (int, float)) or not (0.0 <= float(rate) <= 1.0):
        rate = 0.5
    data['rate'] = float(rate)
else:
    data['rate'] = 0.5

tensorflow.keras.layers.SpatialDropout1D(**data)