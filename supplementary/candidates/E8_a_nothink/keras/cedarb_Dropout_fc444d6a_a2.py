import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/fc444d6a68eacb25890327f43ad81f61334d3e23.p', 'rb'))

if 'rate' in data and isinstance(data['rate'], (int, float)):
    data['rate'] = float(data['rate'])
    if not (0.0 <= data['rate'] < 1.0):
        data['rate'] = 0.5

tensorflow.keras.layers.Dropout(**data)