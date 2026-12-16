import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/d518faf08d3e66aab4b9db11eeb08c6dec753046.p', 'rb'))
# rate was removed because it was an array; dropout rate is now the default (0.5) for all channels
data.pop('rate', None)
tensorflow.keras.layers.SpatialDropout1D(**data)