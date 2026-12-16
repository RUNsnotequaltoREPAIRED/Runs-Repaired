import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout2D/1d7017b5641a75c0ea45c8231a570fc5400a88a3.p', 'rb'))
# 'rate' was removed: it was an array-like value, which is invalid for the scalar dropout rate; dropout rate semantics are now the layer default.
data.pop('rate', None)
tensorflow.keras.layers.SpatialDropout2D(**data)