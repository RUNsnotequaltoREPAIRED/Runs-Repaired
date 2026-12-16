import pickle
import numpy as np
import tensorflow

path = './tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LeakyReLU/c878545a41cbcd271a60a61ebe94c8ffe6b3fc67.p'
data = pickle.load(open(path, 'rb'))

if 'negative_slope' in data and data['negative_slope'] is not None:
    slope = float(data['negative_slope'])
    if slope < 0:
        slope = abs(slope)
    data['negative_slope'] = slope

tensorflow.keras.layers.LeakyReLU(**data)