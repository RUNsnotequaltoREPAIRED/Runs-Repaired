import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/3366f136b7f7907f59f7f6d4f47c7e5de2aa1658.p', 'rb'))

def manual_variable_initialization(value):
    value = np.asarray(value).ravel()[0]
    tensorflow.keras.backend._manual_variable_init = bool(value)

manual_variable_initialization(**data)