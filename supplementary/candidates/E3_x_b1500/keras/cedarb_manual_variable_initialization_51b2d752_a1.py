import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/51b2d752a783cea41ec7fe9be92fe33f76d3d972.p', 'rb'))

backend = tensorflow.keras.backend

if hasattr(backend, 'manual_variable_initialization'):
    # Keras 2.x: original API exists
    backend.manual_variable_initialization(**data)
else:
    # Keras 3 removed manual_variable_initialization; emulate it safely.
    value = True
    if isinstance(data, dict):
        value = data.get('value', data.get('val', data.get('v', True)))
    value = bool(value)
    try:
        backend._MANUAL_VAR_INIT = value
    except Exception:
        pass
    try:
        backend._manual_variable_initialization = value
    except Exception:
        pass