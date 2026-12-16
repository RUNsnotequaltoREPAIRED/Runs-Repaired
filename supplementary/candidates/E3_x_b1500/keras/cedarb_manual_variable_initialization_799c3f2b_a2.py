import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/799c3f2b4f4aead16d15eccf6519a56734a75e3e.p', 'rb'))

backend = tensorflow.keras.backend

if hasattr(backend, 'manual_variable_initialization'):
    backend.manual_variable_initialization(**data)
else:
    # manual_variable_initialization was removed from newer Keras versions.
    # Emulate it by setting the internal flag if it exists, otherwise no-op.
    value = data.get('value', False)
    if hasattr(backend, '_MANUAL_VAR_INIT'):
        backend._MANUAL_VAR_INIT = value