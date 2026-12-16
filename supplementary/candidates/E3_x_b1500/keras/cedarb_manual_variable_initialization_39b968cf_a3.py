import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/39b968cf0fbd4306adba46aeb53db9fa95266f59.p', 'rb'))

backend = tensorflow.keras.backend

if hasattr(backend, 'manual_variable_initialization'):
    backend.manual_variable_initialization(**data)
else:
    # Emulate legacy tf.keras.backend.manual_variable_initialization(value)
    value = data.get('value', False) if isinstance(data, dict) and data else False
    if hasattr(backend, '_MANUAL_VAR_INIT'):
        backend._MANUAL_VAR_INIT = value
    # Otherwise the backend controls variable initialization automatically; no-op.