import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ActivityRegularization/0bc27506b354e25e6ae7bbf66ca2a72f3fb36501.p', 'rb'))

# Sanitize regularization arguments: l1/l2 must be non-negative finite floats
for key in ('l1', 'l2'):
    if key in data and data[key] is not None:
        value = float(data[key])
        if not np.isfinite(value) or value < 0:
            value = 0.0
        data[key] = value

tensorflow.keras.layers.ActivityRegularization(**data)