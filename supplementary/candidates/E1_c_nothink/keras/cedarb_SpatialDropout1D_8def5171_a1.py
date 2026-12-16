import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/8def51717971e4f9db84fd64c936ce79ccbf9967.p', 'rb'))
# "rate" removed: array-valued rate caused ambiguous truth value; default dropout rate 0.25 is used, which may alter dropout strength downstream
data.pop('rate', None)
tensorflow.keras.layers.SpatialDropout1D(**data)