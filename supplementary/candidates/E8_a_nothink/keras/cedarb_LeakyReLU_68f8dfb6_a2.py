import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LeakyReLU/68f8dfb6cea3781269e16b61db008eac02ed53e8.p', 'rb'))
if 'alpha' in data:
    data['alpha'] = abs(float(data['alpha']))
if 'negative_slope' in data:
    data['negative_slope'] = abs(float(data['negative_slope']))
tensorflow.keras.layers.LeakyReLU(**data)