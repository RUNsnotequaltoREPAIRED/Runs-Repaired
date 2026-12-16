import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/7a14b35137a02e03f86f04a7d722661eb251d802.p', 'rb'))
# rate was removed; layer default rate (0) applies, no layout semantics affected
data.pop('rate', None)
tensorflow.keras.layers.SpatialDropout1D(**data)