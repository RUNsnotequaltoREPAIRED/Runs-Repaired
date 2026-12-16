import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ActivityRegularization/9166face5d0f93adeb2333cb2492ec3307096fc6.p', 'rb'))

# Sanitize invalid negative regularization arguments (must be non-negative floats)
for key in ('l1', 'l2'):
    if key in data and data[key] is not None:
        try:
            val = float(data[key])
        except (TypeError, ValueError):
            continue
        if val < 0:
            data[key] = abs(val)

tensorflow.keras.layers.ActivityRegularization(**data)