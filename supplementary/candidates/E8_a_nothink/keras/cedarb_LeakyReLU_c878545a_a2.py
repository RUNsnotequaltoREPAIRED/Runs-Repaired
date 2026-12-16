import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LeakyReLU/c878545a41cbcd271a60a61ebe94c8ffe6b3fc67.p', 'rb'))
if 'alpha' in data:
    data['negative_slope'] = data.pop('alpha')
if 'negative_slope' in data and (data['negative_slope'] is None or data['negative_slope'] < 0):
    data['negative_slope'] = 0.3
tensorflow.keras.layers.LeakyReLU(**data)