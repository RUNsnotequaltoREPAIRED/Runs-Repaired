import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/b1a2b3cc1d5d9df2c21c6063e7db06f22221283d.p', 'rb'))
# 'rate' was removed: it was an array (ambiguous truth value); the layer now uses its default rate, so downstream dropout probability differs from the original test intent.
tensorflow.keras.layers.SpatialDropout1D(**data)