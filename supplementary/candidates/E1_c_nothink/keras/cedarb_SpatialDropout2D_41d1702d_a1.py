import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout2D/41d1702da69f909ce8d3a4f1c0c1bf62e41fdcab.p', 'rb'))
# 'rate' was passed as an array; the layer requires a scalar rate, so it has been removed.
tensorflow.keras.layers.SpatialDropout2D(**data)