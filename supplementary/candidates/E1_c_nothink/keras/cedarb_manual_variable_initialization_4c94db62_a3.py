import pickle
import numpy as np
import tensorflow as tf

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/4c94db62009a2c177346441d6b8fc849aab14b51.p', 'rb'))

try:
    tf.keras.backend.manual_variable_initialization(**data)
except AttributeError:
    # manual_variable_initialization is a global flag, not a function, in this version
    tf.keras.backend.manual_variable_initialization = data.get('value', True)