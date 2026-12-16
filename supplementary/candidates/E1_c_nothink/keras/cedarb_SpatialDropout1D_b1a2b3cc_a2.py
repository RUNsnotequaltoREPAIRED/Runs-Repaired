import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/b1a2b3cc1d5d9df2c21c6063e7db06f22221283d.p', 'rb'))
# Note: 'rate' (an array) was removed; Dropout rate is now the default (0.5), which does not alter tensor layout semantics.
data.pop('rate', None)
tensorflow.keras.layers.SpatialDropout1D(**data)