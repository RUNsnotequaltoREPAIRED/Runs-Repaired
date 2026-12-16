import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/fc444d6a68eacb25890327f43ad81f61334d3e23.p', 'rb'))
# 'rate' removed: it was a non-scalar array; Dropout expects a scalar rate, so layer now defaults to rate=0.5
data.pop('rate', None)
tensorflow.keras.layers.Dropout(**data)