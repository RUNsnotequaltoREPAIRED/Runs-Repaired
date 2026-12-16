import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout2D/bb7b12ee273f70fa4447921d443580e598ab98f0.p', 'rb'))

if isinstance(data, dict) and 'rate' in data and isinstance(data['rate'], tuple):
    data['rate'] = float(data['rate'][0])

tensorflow.keras.layers.SpatialDropout2D(**data)