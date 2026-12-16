import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/540cf4205e6edae83d7d7d773badb844149099d5.p', 'rb'))

if hasattr(tensorflow.keras.backend, 'manual_variable_initialization'):
    tensorflow.keras.backend.manual_variable_initialization(**data)
else:
    _manual_var_init = data.get('state', False)
    tensorflow.keras.backend._MANUAL_VAR_INIT = _manual_var_init