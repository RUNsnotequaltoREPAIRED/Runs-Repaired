import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/7c6c56e4060cecfb16e234f2a9b40fa2b43b48c7.p', 'rb'))
# 'rate' was removed; it was an array, causing ambiguous truth value in rate range validation
data.pop('rate', None)
tensorflow.keras.layers.Dropout(**data)