```python
import pickle
import numpy as np
import tensorflow

data = pickle.load(open(
    './tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/'
    'tf.keras.backend.manual_variable_initialization/'
    'ff74380ca30bf2981c89f82e606191f251cfa919.p', 'rb'))


def _candidate_backends():
    backends = []
    try:
        backends.append(tensorflow.keras.backend)
    except Exception:
        pass
    try:
        backends.append(tensorflow.compat.v1.keras.backend)
    except Exception:
        pass
    try:
        import keras
        backends.append(keras.backend)
    except Exception:
        pass
    return backends


def manual_variable_initialization(value=True, **_extra):
    """Compatibility shim for tf.keras.backend.manual_variable_initialization.

    The API was removed in newer Keras versions, so try each available
    backend, fall back to the internal flag, and no-op if none exist.
    """
    for backend in _candidate_backends():
        if hasattr(backend, 'manual_variable_initialization'):
            try:
                backend.manual_variable_initialization