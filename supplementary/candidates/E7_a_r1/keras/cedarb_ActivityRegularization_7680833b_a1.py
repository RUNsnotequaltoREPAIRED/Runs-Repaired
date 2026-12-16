import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ActivityRegularization/7680833b7a81abb6119853e795288b01bc70eccd.p', 'rb'))

# Sanitize regularization arguments: must be non-negative finite floats.
for key in ('l1', 'l2'):
    if key in data and data[key] is not None:
        try:
            v = float(data[key])
        except (TypeError, ValueError):
            v = 0.0
        if not np.isfinite(v) or v < 0.0:
            v = 0.0
        data[key] = v

tensorflow.keras.layers.ActivityRegularization(**data)