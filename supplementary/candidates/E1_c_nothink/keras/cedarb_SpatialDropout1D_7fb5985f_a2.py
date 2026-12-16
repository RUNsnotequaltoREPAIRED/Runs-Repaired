import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/7fb5985f23a2f3a665040c7ec888e4b418169c9c.p', 'rb'))
# 'rate' was removed because it was an array, which caused an ambiguous truth value in the rate validation; the layer will use its default dropout rate (0.5), so downstream users must not assume the original (array) rate applies elementwise.
tensorflow.keras.layers.SpatialDropout1D(**data)