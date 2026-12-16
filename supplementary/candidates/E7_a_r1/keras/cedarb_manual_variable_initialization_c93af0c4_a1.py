import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/c93af0c485d2c47d4e8710e20191f90f8402b60c.p', 'rb'))

if hasattr(tensorflow.keras.backend, 'manual_variable_initialization'):
    tensorflow.keras.backend.manual_variable_initialization(**data)
else:
    # manual_variable_initialization was removed in newer Keras versions.
    # Emulate its behavior (global flag setter) as a no-op fallback.
    _MANUAL_VAR_INIT = False

    def manual_variable_initialization(value=None, **kwargs):
        global _MANUAL_VAR_INIT
        _MANUAL_VAR_INIT = bool(value) if value is not None else True
        return None

    manual_variable_initialization(**data)