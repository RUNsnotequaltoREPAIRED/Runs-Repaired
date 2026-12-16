import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout2D/41d1702da69f909ce8d3a4f1c0c1bf62e41fdcab.p', 'rb'))
if 'rate' in data:
    rate = float(data['rate'])
    if rate < 0.0:
        rate = 0.0
    elif rate >= 1.0:
        rate = 0.5
    data['rate'] = rate
tensorflow.keras.layers.SpatialDropout2D(**data)