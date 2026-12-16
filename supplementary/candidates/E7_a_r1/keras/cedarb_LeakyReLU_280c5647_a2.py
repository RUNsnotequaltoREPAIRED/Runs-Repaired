import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LeakyReLU/280c56473a186043e55644827fe1e06a187db8a8.p', 'rb'))

# The 'alpha' argument is deprecated in newer Keras versions; map it to 'negative_slope'.
if 'alpha' in data:
    alpha = data.pop('alpha')
    data.setdefault('negative_slope', alpha)

# LeakyReLU requires a non-negative float for negative_slope; sanitize invalid values.
slope = data.get('negative_slope')
if slope is None:
    data['negative_slope'] = 0.3
else:
    slope = float(slope)
    if slope < 0:
        slope = abs(slope)
    data['negative_slope'] = slope

tensorflow.keras.layers.LeakyReLU(**data)