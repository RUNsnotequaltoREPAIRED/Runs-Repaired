import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/6988f95331fb2c2960b84084c844645cbc5f2f79.p', 'rb'))


def _manual_variable_initialization(value):
    """Compatibility shim for keras.backend.manual_variable_initialization.

    Sets the manual variable initialization flag. This boolean flag
    determines whether variables should be initialized automatically upon
    instantiation (default) or if the user should handle initialization.
    """
    tensorflow.keras.backend._MANUAL_VAR_INIT = value


if hasattr(tensorflow.keras.backend, 'manual_variable_initialization'):
    tensorflow.keras.backend.manual_variable_initialization(**data)
else:
    _manual_variable_initialization(**data)