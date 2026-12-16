import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LeakyReLU/aa98e4362e9d2e085169d39b1fb8c55d8b2cc9d6.p', 'rb'))

# Normalize the deprecated 'alpha' argument to 'negative_slope'
if 'alpha' in data:
    alpha = data.pop('alpha')
    data.setdefault('negative_slope', alpha)

# Sanitize 'negative_slope': it must be a non-negative float
if 'negative_slope' in data:
    val = data['negative_slope']
    if val is None:
        data['negative_slope'] = 0.3
    else:
        val = float(val)
        if val < 0:
            val = abs(val)
        data['negative_slope'] = val

tensorflow.keras.layers.LeakyReLU(**data)