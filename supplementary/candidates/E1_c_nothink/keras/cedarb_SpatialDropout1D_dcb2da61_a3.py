import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/dcb2da61b0dc29154127121915446469f0ff60c5.p', 'rb'))
# 'rate' was removed: it was an array-like value, which is invalid for a scalar dropout rate
if 'rate' in data:
    del data['rate']
tensorflow.keras.layers.SpatialDropout1D(**data)