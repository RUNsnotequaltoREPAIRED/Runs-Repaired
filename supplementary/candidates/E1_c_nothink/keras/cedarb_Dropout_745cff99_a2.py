import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/745cff99f1ffc10f8d0ec9bd5ee1838a8bf1ecc5.p', 'rb'))
# NOTE: 'rate' was removed because it was an array; default rate=0.5 is used, which may change dropout behavior downstream.
data.pop('rate', None)
tensorflow.keras.layers.Dropout(**data)