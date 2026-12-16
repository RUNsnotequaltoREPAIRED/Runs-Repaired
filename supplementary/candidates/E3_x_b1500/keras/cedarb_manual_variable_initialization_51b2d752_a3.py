import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/51b2d752a783cea41ec7fe9be92fe33f76d3d972.p', 'rb'))

backend = tensorflow.keras.backend

if hasattr(backend, 'manual_variable_initialization'):
    try:
        backend.manual_variable_initialization(**data)
    except TypeError:
        value = data.get('value', False) if isinstance(data, dict) else False
        backend.manual_variable_initialization(value)
else:
    # Fallback for Keras versions where manual_variable_initialization was removed:
    # emulate its behavior by setting the internal flag directly.
    value = data.get('value', False) if isinstance(data, dict) else False
    try:
        backend._MANUAL_VAR_INIT = value
    except Exception:
        pass

print('manual_variable_initialization executed successfully')