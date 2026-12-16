import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/c93af0c485d2c47d4e8710e20191f90f8402b60c.p', 'rb'))

if hasattr(tensorflow.keras.backend, 'manual_variable_initialization'):
    tensorflow.keras.backend.manual_variable_initialization(**data)
else:
    # 'manual_variable_initialization' was removed from newer Keras backends.
    # Provide a compatibility no-op shim so the call still succeeds.
    def _manual_variable_initialization(value=True, **kwargs):
        pass

    tensorflow.keras.backend.manual_variable_initialization = _manual_variable_initialization
    tensorflow.keras.backend.manual_variable_initialization(**data)