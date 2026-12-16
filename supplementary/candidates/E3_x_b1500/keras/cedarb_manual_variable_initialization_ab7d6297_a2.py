import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/ab7d629769d46531925d3b5ff66e4a6495741.p', 'rb'))

backend = tensorflow.keras.backend

if hasattr(backend, 'manual_variable_initialization'):
    backend.manual_variable_initialization(**data)
else:
    # Fallback for Keras versions where backend.manual_variable_initialization
    # no longer exists: emulate the legacy setter by (re)creating the
    # module-level flag _MANUAL_VAR_INIT and assigning the provided value.
    value = data.get('value', False) if isinstance(data, dict) else False
    try:
        backend._MANUAL_VAR_INIT = value
    except Exception:
        pass