import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/c93af0c485d2c47d4e8710e20191f90f8402b60c.p', 'rb'))

if hasattr(tensorflow.keras.backend, 'manual_variable_initialization'):
    tensorflow.keras.backend.manual_variable_initialization(**data)
else:
    data = data if data else {}
    value = data.get('value', True)
    tensorflow.keras.backend.variable = tensorflow.keras.backend.variable
    # manual_variable_initialization was removed in newer Keras versions;
    # emulate it as a no-op setting.
    class _ManualVarInit:
        def __init__(self, value):
            self.value = value
        def __enter__(self):
            return self
        def __exit__(self, exc_type, exc_value, traceback):
            return False
    with _ManualVarInit(value):
        pass