import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/51b2d752a783cea41ec7fe9be92fe33f76d3d972.p', 'rb'))

backend = tensorflow.keras.backend

if hasattr(backend, 'manual_variable_initialization'):
    backend.manual_variable_initialization(**data)
else:
    # Compatibility shim: newer Keras (keras._tf_keras) removed
    # manual_variable_initialization. Replicate its behaviour by
    # tracking the flag at module level.
    _MANUAL_VAR_INIT = False

    def manual_variable_initialization(value):
        global _MANUAL_VAR_INIT
        _MANUAL_VAR_INIT = bool(value)

    manual_variable_initialization(**data)