import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ActivityRegularization/7680833b7a81abb6119853e795288b01bc70eccd.p', 'rb'))

# Sanitize regularizer strength arguments: l1/l2 must be non-negative finite floats
for key in ('l1', 'l2'):
    if key in data:
        try:
            value = float(data[key])
        except (TypeError, ValueError):
            value = 0.0
        if np.isnan(value) or np.isinf(value) or value < 0:
            value = 0.0
        data[key] = value

tensorflow.keras.layers.ActivityRegularization(**data)