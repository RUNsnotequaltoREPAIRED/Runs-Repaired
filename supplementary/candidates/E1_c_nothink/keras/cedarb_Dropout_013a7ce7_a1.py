import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/013a7ce7b5aa1717151db7200266594f26f0b4e0.p', 'rb'))
# NOTE: invalid `rate` argument removed; Dropout now uses the layer default dropout rate, which may alter regularization strength for downstream users.
data.pop('rate', None)
tensorflow.keras.layers.Dropout(**data)