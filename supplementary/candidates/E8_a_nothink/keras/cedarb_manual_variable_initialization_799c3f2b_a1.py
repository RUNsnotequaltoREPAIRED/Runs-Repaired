import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/799c3f2b4f4aead16d15eccf6519a56734a75e3e.p', 'rb'))

try:
    tensorflow.keras.backend.manual_variable_initialization(**data)
except AttributeError:
    if hasattr(tensorflow.keras.backend, 'manual_variable_initialization'):
        tensorflow.keras.backend.manual_variable_initialization(**data)
    else:
        def manual_variable_initialization(value=False):
            """No-op fallback for removed manual_variable_initialization."""
            pass
        tensorflow.keras.backend.manual_variable_initialization = manual_variable_initialization
        tensorflow.keras.backend.manual_variable_initialization(**data)