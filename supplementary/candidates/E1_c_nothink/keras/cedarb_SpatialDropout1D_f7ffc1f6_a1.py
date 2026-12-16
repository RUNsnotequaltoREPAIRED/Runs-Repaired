import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/f7ffc1f6a3e817145157e81a45ad3b7fa540f8bd.p', 'rb'))
# Removed invalid `rate` (8.37e+307, out of [0,1]); layer uses default rate=0.0 dropout
data.pop('rate', None)
tensorflow.keras.layers.SpatialDropout1D(**data)