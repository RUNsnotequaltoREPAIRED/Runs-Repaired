import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/0961b4b67c4f6069b13af031dbb73dcc33bd8dff.p', 'rb'))
# The invalid rate argument was removed; rate defaults to 0.5, which does not affect tensor layout.
data.pop('rate', None)
tensorflow.keras.layers.SpatialDropout1D(**data)