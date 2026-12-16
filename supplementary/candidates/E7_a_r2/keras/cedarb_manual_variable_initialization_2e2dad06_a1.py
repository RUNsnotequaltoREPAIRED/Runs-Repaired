import pickle
import numpy as np
import tensorflow

data = pickle.load(open(
    './tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/'
    'tf.keras.backend.manual_variable_initialization/'
    '2e2dad067fcd8cb824ee998e73fb95b6b753eb27.p', 'rb'))

backend = tensorflow.keras.backend

if hasattr(backend, 'manual_variable_initialization'):
    # Original API (TF <= 2.x / Keras 2 backend)
    backend.manual_variable_initialization(**data)
else:
    # 'manual_variable_initialization' was removed in newer Keras versions.
    # Emulate it by setting the underlying backend flag when available.
    try:
        value = data.get('value', False) if isinstance(data, dict) else False
        backend._MANUAL_VAR_INIT = bool(value)
    except Exception:
        # Flag no longer exists / cannot be set; safe no-op.
        pass