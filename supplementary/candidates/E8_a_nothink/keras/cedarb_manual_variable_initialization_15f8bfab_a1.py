import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/15f8bfabd1d65fb29359e4b82d609e34dacd5a00.p', 'rb'))

def manual_variable_initialization(value=None, **kwargs):
    return None

if not hasattr(tensorflow.keras.backend, 'manual_variable_initialization'):
    tensorflow.keras.backend.manual_variable_initialization = manual_variable_initialization

tensorflow.keras.backend.manual_variable_initialization(**data)