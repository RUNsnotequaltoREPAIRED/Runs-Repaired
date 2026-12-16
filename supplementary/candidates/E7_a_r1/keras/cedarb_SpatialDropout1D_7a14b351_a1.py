import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/7a14b35137a02e03f86f04a7d722661eb251d802.p', 'rb'))

# Sanitize the `rate` argument: SpatialDropout1D expects a float in [0, 1].
rate = data.get('rate', 0.5)
if isinstance(rate, (list, tuple, np.ndarray)):
    rate = rate[0] if len(rate) > 0 else 0.5
try:
    rate = float(rate)
except (TypeError, ValueError):
    rate = 0.5
if not (0.0 <= rate <= 1.0):
    rate = 0.5
data['rate'] = rate

tensorflow.keras.layers.SpatialDropout1D(**data)