import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/0754e0070bc3448c914813a010a5fcd3d1edca82.p', 'rb'))
# 'rate' was removed: it was an array, which is invalid for a scalar dropout rate; default rate semantics apply.
data.pop('rate', None)
tensorflow.keras.layers.SpatialDropout1D(**data)