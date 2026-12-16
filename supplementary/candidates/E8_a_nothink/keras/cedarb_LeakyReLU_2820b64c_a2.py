import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LeakyReLU/2820b64cd447cc08b1b5cccd923225e42dc2f967.p', 'rb'))
if 'alpha' in data:
    data['negative_slope'] = data.pop('alpha')
data['negative_slope'] = abs(float(data.get('negative_slope', 0.3)))
if data['negative_slope'] == 0:
    data['negative_slope'] = 0.3
tensorflow.keras.layers.LeakyReLU(**data)