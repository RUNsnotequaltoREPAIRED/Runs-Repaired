import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/dcb2da61b0dc29154127121915446469f0ff60c5.p', 'rb'))
if 'rate' in data and data['rate'] is not None:
    rate = float(data['rate'])
    rate = min(max(rate, 0.0), 1.0)
    data['rate'] = rate
tensorflow.keras.layers.SpatialDropout1D(**data)