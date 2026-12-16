import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/3366f136b7f7907f59f7f6d4f47c7e5de2aa1658.p', 'rb'))

backend = tensorflow.keras.backend

if hasattr(backend, 'manual_variable_initialization'):
    backend.manual_variable_initialization(**data)
else:
    # manual_variable_initialization was removed in newer Keras versions.
    # Emulate its behavior by setting the flag directly on the backend module.
    value = data.get('value', False) if isinstance(data, dict) else False
    try:
        tensorflow.keras.backend.manual_variable_initialization = value
    except Exception:
        pass