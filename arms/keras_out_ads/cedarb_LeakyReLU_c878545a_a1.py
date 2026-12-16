import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LeakyReLU/c878545a41cbcd271a60a61ebe94c8ffe6b3fc67.p', 'rb'))
if isinstance(data, dict) and 'negative_slope' in data:
    ns = data['negative_slope']
    if ns is None or ns < 0:
        data['negative_slope'] = 0.0
tensorflow.keras.layers.LeakyReLU(**data)