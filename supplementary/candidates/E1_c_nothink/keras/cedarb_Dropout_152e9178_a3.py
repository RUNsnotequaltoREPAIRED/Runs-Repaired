import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/152e917867c211aae3b59ae07791c9f7ffe99a98.p', 'rb'))
# 'rate' removed: it was an array, which is invalid for a scalar dropout probability; default rate=0.5 now applies
data.pop('rate', None)
tensorflow.keras.layers.Dropout(**data)