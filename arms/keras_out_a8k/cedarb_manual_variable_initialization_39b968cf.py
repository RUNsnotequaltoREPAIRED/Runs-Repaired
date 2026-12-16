import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/39b968cf0fbd4306adba46aeb53db9fa95266f59.p', 'rb'))

backend = tensorflow.keras.backend
_fn = getattr(backend, 'manual_variable_initialization', None)
if _fn is not None:
    _fn(**data)
else:
    # Fallback for newer Keras versions where the public API was removed:
    # set the internal flag directly if available, otherwise no-op.
    _value = data.get('value', data.get('val', True))
    if hasattr(backend, '_MANUAL_VAR_INIT'):
        backend._MANUAL_VAR_INIT = _value