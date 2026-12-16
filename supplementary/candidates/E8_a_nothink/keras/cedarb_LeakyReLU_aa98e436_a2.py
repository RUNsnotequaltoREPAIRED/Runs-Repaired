import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LeakyReLU/aa98e4362e9d2e085169d39b1fb8c55d8b2cc9d6.p', 'rb'))
if 'alpha' in data:
    data['negative_slope'] = data.pop('alpha')
if data.get('negative_slope') is None or data.get('negative_slope') < 0:
    data['negative_slope'] = 0.3
tensorflow.keras.layers.LeakyReLU(**data)