import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ActivityRegularization/da41b5b82dd0b1dec0b37d465c089cedd3cf120f.p', 'rb'))

# Sanitize regularizer arguments: l1/l2 must be non-negative finite floats
for key in ('l1', 'l2'):
    if key in data and data[key] is not None:
        try:
            val = float(data[key])
        except (TypeError, ValueError):
            data[key] = 0.0
            continue
        if not np.isfinite(val) or val < 0:
            val = 0.0
        data[key] = val

tensorflow.keras.layers.ActivityRegularization(**data)