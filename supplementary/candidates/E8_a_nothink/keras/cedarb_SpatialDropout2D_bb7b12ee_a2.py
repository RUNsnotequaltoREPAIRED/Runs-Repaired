import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout2D/bb7b12ee273f70fa4447921d443580e598ab98f0.p', 'rb'))
if 'rate' in data:
    rate = float(data['rate'])
    if rate < 0.0:
        rate = 0.0
    elif rate > 1.0:
        rate = 1.0
    data['rate'] = rate
tensorflow.keras.layers.SpatialDropout2D(**data)