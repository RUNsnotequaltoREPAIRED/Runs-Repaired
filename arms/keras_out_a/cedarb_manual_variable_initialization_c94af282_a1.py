import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/c94af282f48a3988f9bc3a067d039159b48c858c.p', 'rb'))

backend = tensorflow.keras.backend

if hasattr(backend, 'manual_variable_initialization'):
    backend.manual_variable_initialization(**data)
else:
    value = data.get('value', True) if isinstance(data, dict) else True
    try:
        import tf_keras
        if hasattr(tf_keras.backend, 'manual_variable_initialization'):
            tf_keras.backend.manual_variable_initialization(value=value)
        else:
            tf_keras.backend._MANUAL_VAR_INIT = value
    except Exception:
        backend._MANUAL_VAR_INIT = value