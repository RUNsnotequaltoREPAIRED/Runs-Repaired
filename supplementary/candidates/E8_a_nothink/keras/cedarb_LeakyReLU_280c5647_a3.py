import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LeakyReLU/280c56473a186043e55644827fe1e06a187db8a8.p', 'rb'))
if 'alpha' in data:
    data['negative_slope'] = data.pop('alpha')
if 'negative_slope' in data and data['negative_slope'] is not None and data['negative_slope'] < 0:
    data['negative_slope'] = abs(data['negative_slope'])
if data.get('negative_slope', 0.2) is None:
    data['negative_slope'] = 0.2
tensorflow.keras.layers.LeakyReLU(**data)