import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/540cf4205e6edae83d7d7d773badb844149099d5.p', 'rb'))

backend = tensorflow.keras.backend

if hasattr(backend, 'manual_variable_initialization'):
    backend.manual_variable_initialization(**data)
else:
    # Emulate manual_variable_initialization for newer Keras versions
    # where the API was removed.
    try:
        value = data.get('value', True)
    except AttributeError:
        value = True
    if hasattr(backend, '_MANUAL_VAR_INIT'):
        backend._MANUAL_VAR_INIT = value