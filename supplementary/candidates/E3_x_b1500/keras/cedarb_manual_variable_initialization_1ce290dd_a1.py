import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/1ce290ddc7bde1e64319c0736b4fc06f11897a81.p', 'rb'))

backend = tensorflow.keras.backend

if hasattr(backend, 'manual_variable_initialization'):
    backend.manual_variable_initialization(**data)
else:
    # Keras 3 removed this flag; fall back to the legacy Keras 2 backend.
    try:
        tensorflow.compat.v1.keras.backend.manual_variable_initialization(**data)
    except (AttributeError, ImportError):
        # No legacy backend available. In Keras 3 variables are created and
        # initialized eagerly by default, so this call is effectively a no-op.
        pass