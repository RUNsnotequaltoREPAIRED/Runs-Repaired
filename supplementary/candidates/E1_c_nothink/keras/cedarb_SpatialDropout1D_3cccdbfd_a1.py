import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/3cccdbfd45b71bec03c0d280e86dc7ac2f489e60.p', 'rb'))
# Removed invalid argument `rate` (out-of-range value); SpatialDropout1D will use its default dropout rate
data.pop('rate', None)
tensorflow.keras.layers.SpatialDropout1D(**data)