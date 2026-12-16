import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout3D/f9f39328d027e57ac44b0ffb37e1d87945c00d2e.p', 'rb'))
# The removed 'rate' argument was an array-like value; default scalar rate (0.5) is used, so per-channel dropout intensity is no longer user-specified.
data.pop('rate', None)
tensorflow.keras.layers.SpatialDropout3D(**data)