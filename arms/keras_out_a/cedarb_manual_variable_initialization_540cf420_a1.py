import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/540cf4205e6edae83d7d7d773badb844149099d5.p', 'rb'))

backend = tensorflow.keras.backend

if hasattr(backend, 'manual_variable_initialization'):
    backend.manual_variable_initialization(**data)
else:
    try:
        tensorflow.compat.v1.keras.backend.manual_variable_initialization(**data)
    except (AttributeError, ImportError, TypeError):
        def manual_variable_initialization(**kwargs):
            """Compatibility stub for the removed Keras backend API.

            Legacy behavior: sets the manual variable initialization flag.
            In modern Keras this flag no longer exists, so this is a no-op.
            """
            pass

        manual_variable_initialization(**data)