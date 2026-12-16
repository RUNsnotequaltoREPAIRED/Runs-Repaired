import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/01ffbb96fbe7b533ac6e4e340498b2cfb8c34586.p', 'rb'))
# 'rate' was removed: it was an array instead of a scalar float; layer now uses the default dropout rate.
data.pop('rate', None)
tensorflow.keras.layers.SpatialDropout1D(**data)