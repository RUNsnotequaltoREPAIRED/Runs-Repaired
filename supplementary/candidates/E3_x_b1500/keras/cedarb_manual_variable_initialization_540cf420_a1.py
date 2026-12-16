import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/540cf4205e6edae83d7d7d773badb844149099d5.p', 'rb'))


def _manual_variable_initialization(value):
    # Emulate legacy keras.backend.manual_variable_initialization,
    # which only toggled an internal flag on the backend module.
    try:
        tensorflow.keras.backend._MANUAL_VAR_INIT = bool(value)
    except Exception:
        pass
    try:
        tensorflow.keras.backend.manual_variable_initialization = bool(value)
    except Exception:
        pass


if hasattr(tensorflow.keras.backend, 'manual_variable_initialization') and callable(
    getattr(tensorflow.keras.backend, 'manual_variable_initialization')
):
    tensorflow.keras.backend.manual_variable_initialization(**data)
else:
    _manual_variable_initialization(**data)