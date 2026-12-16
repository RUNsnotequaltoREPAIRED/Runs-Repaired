import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LeakyReLU/4ae51c0652fe112cfc945a9a97e834b3512d3dbe.p', 'rb'))

# Replace deprecated 'alpha' key with 'negative_slope'
if 'alpha' in data:
    data['negative_slope'] = data.pop('alpha')

# Sanitize invalid negative_slope (must be a non-negative float)
if 'negative_slope' in data and data['negative_slope'] is not None:
    value = float(data['negative_slope'])
    if value < 0:
        value = abs(value)
    data['negative_slope'] = value

tensorflow.keras.layers.LeakyReLU(**data)