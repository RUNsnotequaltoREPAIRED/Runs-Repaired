import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/7a14b35137a02e03f86f04a7d722661eb251d802.p', 'rb'))
# 'rate' was removed: it was passed as an empty list instead of a valid float in [0, 1]; default rate (0.5) is now used
data.pop('rate', None)
tensorflow.keras.layers.SpatialDropout1D(**data)