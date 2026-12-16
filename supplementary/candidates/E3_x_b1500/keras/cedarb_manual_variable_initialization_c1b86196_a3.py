import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/c1b861962181fa5952c1a570751b594b7619fd96.p', 'rb'))

# Compatibility shim: manual_variable_initialization was removed in newer Keras versions.
if not hasattr(tensorflow.keras.backend, 'manual_variable_initialization'):
    def _manual_variable_initialization(value=True):
        # In Keras 3+, variables are always initialized on creation;
        # this setter is a no-op kept only for backward compatibility.
        return None
    tensorflow.keras.backend.manual_variable_initialization = _manual_variable_initialization

tensorflow.keras.backend.manual_variable_initialization(**data)