import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout2D/41d1702da69f909ce8d3a4f1c0c1bf62e41fdcab.p', 'rb'))
# 'rate' was removed: it was an array instead of a scalar float; dropout rate must be a single scalar in [0, 1]
data.pop('rate', None)
tensorflow.keras.layers.SpatialDropout2D(**data)