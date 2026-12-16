import pickle
import numpy as np
import tensorflow

# Compatibility shim: manual_variable_initialization was removed from newer keras.backend
if not hasattr(tensorflow.keras.backend, 'manual_variable_initialization'):
    def _manual_variable_initialization(value=True):
        # No-op in Keras 3 / tf_keras backend; manual variable init flag no longer exists
        return value
    tensorflow.keras.backend.manual_variable_initialization = _manual_variable_initialization

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/c94af282f48a3988f9bc3a067d039159b48c858c.p', 'rb'))
# NOTE: if 'value' was present in data, it only toggles the (now no-op) manual init flag; no layout/time_major semantics affected
tensorflow.keras.backend.manual_variable_initialization(**data)