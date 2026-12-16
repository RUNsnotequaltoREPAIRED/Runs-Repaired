import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ActivityRegularization/4d7943f2d9709433a9940495f5b7584548f3b273.p', 'rb'))

# Sanitize regularizer arguments: l1/l2 must be non-negative finite floats
for key in ('l1', 'l2'):
    if key in data:
        try:
            val = float(data[key])
        except (TypeError, ValueError):
            val = 0.0
        if np.isnan(val) or np.isinf(val):
            val = 0.0
        data[key] = abs(val) if val > 0 else 0.0
        if data[key] > 1e6:
            data[key] = 1e-6

tensorflow.keras.layers.ActivityRegularization(**data)