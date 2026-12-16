import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/60cf1ab8664b7da32a66f9853a6a558dbd20fe6f.p', 'rb'))
# Removed 'rate' (was an array, causing ambiguous truth value); the layer now uses its default rate, changing dropout strength semantics for downstream users.
data.pop('rate', None)
tensorflow.keras.layers.SpatialDropout1D(**data)