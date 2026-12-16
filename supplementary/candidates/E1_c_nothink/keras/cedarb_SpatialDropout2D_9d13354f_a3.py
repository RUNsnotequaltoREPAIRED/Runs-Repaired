import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout2D/9d13354f6f576d0de606bb48886cf4e0ef74fb67.p', 'rb'))
# 'rate' was removed: it was an array instead of a scalar, so the layer falls back to its default rate; downstream users must pass a scalar dropout rate.
data.pop('rate', None)
tensorflow.keras.layers.SpatialDropout2D(**data)