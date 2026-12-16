import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LeakyReLU/c878545a41cbcd271a60a61ebe94c8ffe6b3fc67.p', 'rb'))

if 'alpha' in data:
    data['negative_slope'] = data.pop('alpha')

if data.get('negative_slope') is None or data.get('negative_slope', 0) < 0:
    data['negative_slope'] = abs(float(data['negative_slope'])) if data.get('negative_slope') is not None else 0.01

tensorflow.keras.layers.LeakyReLU(**data)