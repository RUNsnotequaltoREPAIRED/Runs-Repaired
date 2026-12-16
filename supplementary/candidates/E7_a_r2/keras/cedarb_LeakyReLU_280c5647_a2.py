import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LeakyReLU/280c56473a186043e55644827fe1e06a187db8a8.p', 'rb'))

# Sanitize the slope argument: LeakyReLU requires a non-negative float.
for key in ('negative_slope', 'alpha'):
    if key in data:
        val = data[key]
        if val is None:
            data[key] = 0.3
        else:
            try:
                val = float(val)
            except (TypeError, ValueError):
                val = 0.3
            if val < 0:
                val = abs(val)
            data[key] = val

tensorflow.keras.layers.LeakyReLU(**data)