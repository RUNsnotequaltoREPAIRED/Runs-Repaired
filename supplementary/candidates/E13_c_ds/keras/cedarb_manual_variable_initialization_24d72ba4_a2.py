import pickle
import numpy as np
import tensorflow

def _manual_variable_initialization(*args, **kwargs):
    return None

if not hasattr(tensorflow.keras.backend, 'manual_variable_initialization'):
    setattr(tensorflow.keras.backend, 'manual_variable_initialization', _manual_variable_initialization)

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/24d72ba43727b10e0c0150524285cbaebc4cfb8d.p', 'rb'))
tensorflow.keras.backend.manual