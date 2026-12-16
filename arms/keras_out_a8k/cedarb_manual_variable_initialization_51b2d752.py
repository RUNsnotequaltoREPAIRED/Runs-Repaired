import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/51b2d752a783cea41ec7fe9be92fe33f76d3d972.p', 'rb'))
data = data or {}

backend = tensorflow.keras.backend

if not hasattr(backend, 'manual_variable_initialization'):
    import keras

    def _manual_variable_initialization(value=True):
        if hasattr(keras, 'config') and hasattr(keras.config, 'set_manual_variable_initialization'):
            keras.config.set_manual_variable_initialization(value)
            return
        try:
            from keras.src.backend.common import global_state
            global_state.set_global_attribute(
                'manual_variable_initialization', value
            )
        except Exception:
            setattr(keras, 'manual_variable_initialization_value', value)

    backend.manual_variable_initialization = _manual_variable_initialization

backend.manual_variable_initialization(**data)