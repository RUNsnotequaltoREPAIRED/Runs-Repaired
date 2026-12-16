import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/c94af282f48a3988f9bc3a067d039159b48c858c.p', 'rb'))

if hasattr(tensorflow.keras.backend, 'manual_variable_initialization'):
    tensorflow.keras.backend.manual_variable_initialization(**data)
else:
    # manual_variable_initialization was removed in newer Keras versions.
    # Emulate its behavior by storing the flag on the backend module.
    def _manual_variable_initialization(value=True, **kwargs):
        tensorflow.keras.backend._MANUAL_VAR_INIT = bool(value)

    _manual_variable_initialization(**data)