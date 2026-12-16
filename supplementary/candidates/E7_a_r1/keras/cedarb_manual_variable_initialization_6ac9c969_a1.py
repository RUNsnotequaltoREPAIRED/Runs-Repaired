import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/6ac9c969d2a1c660c242da6c3fda7eb0692d55cb.p', 'rb'))

backend = tensorflow.keras.backend

if hasattr(backend, 'manual_variable_initialization'):
    backend.manual_variable_initialization(**data)
else:
    # Newer Keras versions removed manual_variable_initialization.
    # Emulate it by setting the internal flag if available, otherwise no-op.
    value = data.get('value', False)
    if hasattr(backend, '_MANUAL_VAR_INIT'):
        backend._MANUAL_VAR_INIT = value