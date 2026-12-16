import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/152e917867c211aae3b59ae07791c9f7ffe99a98.p', 'rb'))
# 'rate' was removed; it was a non-scalar array and does not define a valid dropout probability
data.pop('rate', None)
tensorflow.keras.layers.Dropout(**data)