import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LeakyReLU/dfc78222ae1a4901fcb8d33b7f446daa3415a9ed.p', 'rb'))

# Normalize deprecated `alpha` argument to `negative_slope` for newer Keras versions
if 'alpha' in data:
    alpha = data.pop('alpha')
    data.setdefault('negative_slope', alpha)

# Sanitize the slope value: LeakyReLU requires a non-None, non-negative float
slope = data.get('negative_slope')
if slope is None:
    slope = 0.3
else:
    try:
        slope = float(slope)
    except (TypeError, ValueError):
        slope = 0.3
data['negative_slope'] = abs(slope)

tensorflow.keras.layers.LeakyReLU(**data)