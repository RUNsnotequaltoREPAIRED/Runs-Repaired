import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LeakyReLU/c878545a41cbcd271a60a61ebe94c8ffe6b3fc67.p', 'rb'))

if 'alpha' in data:
    data['negative_slope'] = data.pop('alpha')

slope = data.get('negative_slope')
if slope is None:
    slope = 0.3
slope = float(slope)
if slope < 0:
    slope = abs(slope)
data['negative_slope'] = slope

tensorflow.keras.layers.LeakyReLU(**data)