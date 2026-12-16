import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LeakyReLU/4ae51c0652fe112cfc945a9a97e834b3512d3dbe.p', 'rb'))

# Convert deprecated 'alpha' key to 'negative_slope'
if 'alpha' in data:
    data['negative_slope'] = data.pop('alpha')

# Sanitize negative_slope: must be a non-None, non-negative float
ns = data.get('negative_slope')
if ns is None:
    data['negative_slope'] = 0.3
else:
    ns = float(ns)
    if ns < 0:
        ns = abs(ns)
    data['negative_slope'] = ns

tensorflow.keras.layers.LeakyReLU(**data)