import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/3cccdbfd45b71bec03c0d280e86dc7ac2f489e60.p', 'rb'))

# Sanitize the 'rate' argument: must be a float in [0, 1)
if 'rate' in data:
    try:
        rate_value = float(data['rate'])
    except (TypeError, ValueError):
        rate_value = 0.5
    if not (0.0 <= rate_value < 1.0):
        rate_value = 0.5
    data['rate'] = rate_value

tensorflow.keras.layers.SpatialDropout1D(**data)