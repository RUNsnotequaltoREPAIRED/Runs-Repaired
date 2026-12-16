import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LeakyReLU/4ae51c0652fe112cfc945a9a97e834b3512d3dbe.p', 'rb'))

# Sanitize the slope argument: LeakyReLU requires a non-negative float.
slope = data.pop('alpha', None)
if slope is None:
    slope = data.pop('negative_slope', None)
try:
    if slope is None or float(slope) < 0:
        slope = 0.3
    slope = float(slope)
except (TypeError, ValueError):
    slope = 0.3
data['negative_slope'] = slope

tensorflow.keras.layers.LeakyReLU(**data)