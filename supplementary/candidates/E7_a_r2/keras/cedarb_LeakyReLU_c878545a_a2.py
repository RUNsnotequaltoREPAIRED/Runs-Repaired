import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LeakyReLU/c878545a41cbcd271a60a61ebe94c8ffe6b3fc67.p', 'rb'))

# Sanitize arguments: LeakyReLU requires a non-negative float negative_slope.
if 'alpha' in data:
    data['negative_slope'] = data.pop('alpha')

if 'negative_slope' in data:
    val = data['negative_slope']
    if val is None:
        data['negative_slope'] = 0.3
    elif isinstance(val, (int, float, np.floating)) and np.isnan(val):
        data['negative_slope'] = 0.3
    elif isinstance(val, (int, float, np.floating)) and val < 0:
        data['negative_slope'] = abs(float(val))

tensorflow.keras.layers.LeakyReLU(**data)