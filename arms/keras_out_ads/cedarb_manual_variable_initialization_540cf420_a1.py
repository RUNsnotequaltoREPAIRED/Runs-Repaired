import pickle
import numpy as np
import tensorflow

if not hasattr(tensorflow.keras.backend, 'manual_variable_initialization'):
    def manual_variable_initialization(*args, **kwargs):
        return None
    tensorflow.keras.backend.manual_variable_initialization = manual_variable_initialization

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/540cf4205e6edae83d7d7d773badb844149099d5.p', 'rb'))
tensorflow.keras.backend.manual_variable_initialization(**data)