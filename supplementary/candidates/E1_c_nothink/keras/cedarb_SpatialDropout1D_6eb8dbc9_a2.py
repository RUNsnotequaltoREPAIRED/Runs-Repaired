import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.SpatialDropout1D/6eb8dbc9531c138d6ca2d0a06249217e3a2e3c51.p', 'rb'))
# 'rate' removed: it was passed as an array, causing ambiguous truth-value evaluation; rate defaults to 0.5
tensorflow.keras.layers.SpatialDropout1D(**data)