import pickle
import numpy as np
import tensorflow

pickle_path = 'tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/c1b861962181fa5952c1a570751b594b7619fd96.p'
data = pickle.load(open(pickle_path, 'rb'))

backend = tensorflow.keras.backend

if hasattr(backend, 'manual_variable_initialization') and callable(backend.manual_variable_initialization):
    backend.manual_variable_initialization(**data)
else:
    # 'manual_variable_initialization' was removed in newer Keras versions.
    # Emulate its behavior: set the underlying manual-variable-init flag.
    value = data.get('value', True)
    try:
        from tensorflow.python.keras import backend as _legacy_backend
        _legacy_backend.manual_variable_initialization(value)
    except Exception:
        try:
            backend.manual_variable_initialization = bool(value)
        except Exception:
            pass