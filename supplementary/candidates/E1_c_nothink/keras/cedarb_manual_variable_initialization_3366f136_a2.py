import pickle
import numpy as np
import tensorflow
# manual_variable_initialization no longer exists in this Keras version; the value argument was removed with no runtime layout impact
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/3366f136b7f7907f59f7f6d4f47c7e5de2aa1658.p', 'rb'))
data = {}
tf.keras.backend.manual_variable_initialization(**data)