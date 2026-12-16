import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LeakyReLU/9e58d34cf19486fba66d6529fe2b00d4b8c836ec.p', 'rb'))

# Sanitize slope arguments: LeakyReLU requires a non-negative float.
# Convert legacy 'alpha' key to 'negative_slope' and fix invalid negative values.
if 'alpha' in data:
    alpha = data.pop('alpha')
    if 'negative_slope' not in data:
        data['negative_slope'] = alpha

if 'negative_slope' in data and data['negative_slope'] is not None:
    val = float(data['negative_slope'])
    if val < 0:
        val = abs(val)
    data['negative_slope'] = val

tensorflow.keras.layers.LeakyReLU(**data)