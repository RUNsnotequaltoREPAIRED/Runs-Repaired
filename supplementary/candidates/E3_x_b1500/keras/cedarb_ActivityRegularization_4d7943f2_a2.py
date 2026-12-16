import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ActivityRegularization/4d7943f2d9709433a9940495f5b7584548f3b273.p', 'rb'))

# Sanitize regularizer coefficients: Keras requires non-negative finite floats.
for key in ('l1', 'l2'):
    if key in data and data[key] is not None:
        value = float(data[key])
        if (not np.isfinite(value)) or (value < 0.0):
            value = 0.0
        data[key] = value

tensorflow.keras.layers.ActivityRegularization(**data)