import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LeakyReLU/aa98e4362e9d2e085169d39b1fb8c55d8b2cc9d6.p', 'rb'))
if 'negative_slope' in data:
    if data['negative_slope'] is None or data['negative_slope'] < 0:
        data['negative_slope'] = 0.3
elif 'alpha' in data:
    if data['alpha'] is None or data['alpha'] < 0:
        data['alpha'] = 0.3
tensorflow.keras.layers.LeakyReLU(**data)