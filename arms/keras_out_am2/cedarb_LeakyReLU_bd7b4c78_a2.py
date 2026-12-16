import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LeakyReLU/bd7b4c78cbe641aca3fb2ba89dae80f47c2e652f.p', 'rb'))
if 'negative_slope' in data and (data['negative_slope'] is None or data['negative_slope'] < 0):
    data['negative_slope'] = 0.01
if 'alpha' in data and (data['alpha'] is None or data['alpha'] < 0):
    data['alpha'] = 0.01
tensorflow.keras.layers.LeakyReLU(**data)