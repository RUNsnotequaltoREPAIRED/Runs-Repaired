import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LeakyReLU/c878545a41cbcd271a60a61ebe94c8ffe6b3fc67.p', 'rb'))
if 'negative_slope' in data:
    ns = data['negative_slope']
    if ns is None:
        data['negative_slope'] = 0.3
    else:
        data['negative_slope'] = abs(float(ns))
tensorflow.keras.layers.LeakyReLU(**data)