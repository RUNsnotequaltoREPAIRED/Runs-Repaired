import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/6988f95331fb2c2960b84084c844645cbc5f2f79.p', 'rb'))


def _manual_variable_initialization_compat(**kwargs):
    # Compatibility shim: keras.backend.manual_variable_initialization was
    # removed in Keras 3 (tf_keras). The old function only toggled a global
    # flag controlling deferred variable initialization, which no longer
    # exists in the new backend. This shim safely consumes the same keyword
    # arguments (e.g. value=True/False) and returns the requested value.
    return kwargs.get('value', False)


backend = tensorflow.keras.backend
if hasattr(backend, 'manual_variable_initialization'):
    backend.manual_variable_initialization(**data)
else:
    _manual_variable_initialization_compat(**data)