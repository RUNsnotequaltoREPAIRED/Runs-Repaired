import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/c93af0c485d2c47d4e8710e20191f90f8402b60c.p', 'rb'))


def _manual_variable_initialization(value=True):
    """Shim for the removed tf.keras.backend.manual_variable_initialization API."""
    backend = tensorflow.keras.backend
    if not hasattr(backend, '_manual_variable_init_flag'):
        backend._manual_variable_init_flag = False
    previous = backend._manual_variable_init_flag
    backend._manual_variable_init_flag = bool(value)
    return previous


backend = tensorflow.keras.backend
if hasattr(backend, 'manual_variable_initialization'):
    backend.manual_variable_initialization(**data)
else:
    _manual_variable_initialization(**data)