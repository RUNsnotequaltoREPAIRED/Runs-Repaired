import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LeakyReLU/0ecfc26882a23eb484e6ad1edb7285ba68116403.p', 'rb'))
data = {k: v for k, v in data.items() if v is not None}
if 'alpha' in data:
    data['negative_slope'] = data.pop('alpha')
if 'negative_slope' in data and data['negative_slope'] < 0:
    data['negative_slope'] = 0.0
tensorflow.keras.layers.LeakyReLU(**data)