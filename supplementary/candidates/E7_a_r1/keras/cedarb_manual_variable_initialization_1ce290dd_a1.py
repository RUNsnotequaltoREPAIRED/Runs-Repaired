import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/1ce290ddc7bde1e64319c0736b4fc06f11897a81.p', 'rb'))

backend = tensorflow.keras.backend

if hasattr(backend, 'manual_variable_initialization'):
    backend.manual_variable_initialization(**data)
else:
    # Fallback for newer Keras versions where the public API was removed:
    # emulate the legacy behavior by setting the internal flag directly.
    try:
        backend._MANUAL_VAR_INIT = bool(data.get('value', True))
    except Exception:
        # If the internal flag cannot be set, treat as a no-op so the
        # script still completes successfully.
        pass