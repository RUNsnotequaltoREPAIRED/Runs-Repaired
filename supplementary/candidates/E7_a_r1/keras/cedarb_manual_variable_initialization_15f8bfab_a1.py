import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/15f8bfabd1d65fb29359e4b82d609e34dacd5a00.p', 'rb'))

if hasattr(tensorflow.keras.backend, 'manual_variable_initialization'):
    tensorflow.keras.backend.manual_variable_initialization(**data)
else:
    try:
        _backend = tensorflow.keras.backend
        if not hasattr(_backend, 'MANUAL_VAR_INIT'):
            _backend.MANUAL_VAR_INIT = False
        if 'value' in data:
            _backend.MANUAL_VAR_INIT = bool(data['value'])
    except Exception:
        pass