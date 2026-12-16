import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/c1b861962181fa5952c1a570751b594b7619fd96.p', 'rb'))

backend = tensorflow.keras.backend

if hasattr(backend, 'manual_variable_initialization'):
    backend.manual_variable_initialization(**data)
else:
    # manual_variable_initialization was removed in newer Keras versions.
    # Fall back to the legacy compat API, otherwise emulate as a no-op.
    try:
        tensorflow.compat.v1.keras.backend.manual_variable_initialization(**data)
    except Exception:
        pass