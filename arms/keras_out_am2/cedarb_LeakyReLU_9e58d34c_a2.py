import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LeakyReLU/9e58d34cf19486fba66d6529fe2b00d4b8c836ec.p', 'rb'))
if 'negative_slope' in data and (data['negative_slope'] is None or data['negative_slope'] < 0):
    data['negative_slope'] = 0.3
if 'alpha' in data and (data['alpha'] is None or data['alpha'] < 0):
    data['alpha'] = 0.3
tensorflow.keras.layers.LeakyReLU(**data)