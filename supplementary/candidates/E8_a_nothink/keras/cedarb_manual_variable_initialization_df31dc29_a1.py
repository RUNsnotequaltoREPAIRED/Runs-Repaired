import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/df31dc29f88eef795c1d55e07493dba9edca8822.p', 'rb'))

if hasattr(tensorflow.keras.backend, 'manual_variable_initialization'):
    tensorflow.keras.backend.manual_variable_initialization(**data)
else:
    # manual_variable_initialization was removed in newer Keras versions;
    # emulate it as a no-op with state flag for compatibility.
    class _ManualVarInitCompat:
        def __init__(self, value=False):
            self.value = value

    if not hasattr(tensorflow.keras.backend, '_manual_variable_initialization'):
        tensorflow.keras.backend._manual_variable_initialization = _ManualVarInitCompat(data.get('value', False))
    else:
        tensorflow.keras.backend._manual_variable_initialization.value = data.get('value', False)