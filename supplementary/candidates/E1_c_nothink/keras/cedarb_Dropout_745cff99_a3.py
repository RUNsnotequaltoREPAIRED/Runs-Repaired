import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/745cff99f1ffc10f8d0ec9bd5ee1838a8bf1ecc5.p', 'rb'))
# 'rate' was removed: it was an array, which is invalid for Dropout; the layer will now use the default dropout rate, altering regularization strength but not layer layout.
data.pop('rate', None)
tensorflow.keras.layers.Dropout(**data)