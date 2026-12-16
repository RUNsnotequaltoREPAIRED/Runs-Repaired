import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ActivityRegularization/c57f1eac3e4ea4c65696d5ce1085b20cd355c147.p', 'rb'))

# Sanitize regularization strength arguments so they are valid
# non-negative, finite floats, as required by Keras regularizers.
for key in ('l1', 'l2'):
    if key in data and data[key] is not None:
        try:
            value = float(data[key])
        except (TypeError, ValueError):
            continue
        if np.isnan(value) or np.isinf(value):
            value = 0.0
        elif value < 0:
            value = abs(value)
        data[key] = value

tensorflow.keras.layers.ActivityRegularization(**data)