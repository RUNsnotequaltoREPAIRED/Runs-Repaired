import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/c6333d6d577b486a48cd4ec4591f187187d49f6c.p', 'rb'))
# The pickled `rate` value is an empty container and cannot be coerced to a valid dropout rate; it is removed.
data.pop('rate', None)
tensorflow.keras.layers.SpatialDropout1D(**data)