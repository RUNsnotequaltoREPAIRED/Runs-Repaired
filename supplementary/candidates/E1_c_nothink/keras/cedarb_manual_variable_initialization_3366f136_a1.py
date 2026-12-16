import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/3366f136b7f7907f59f7f6d4f47c7e5de2aa1658.p', 'rb'))
# Restores the legacy manual_variable_initialization entry point removed from newer tf.keras.backend.
if not hasattr(tensorflow.keras.backend, 'manual_variable_initialization'):
    def _manual_variable_initialization(value=None):
        if value is None:
            return tensorflow.compat.v1.keras.backend.manual_variable_initialization()
        tensorflow.compat.v1.keras.backend.manual_variable_initialization(value)
    tensorflow.keras.backend.manual_variable_initialization = _manual_variable_initialization
tensorflow.keras.backend.manual_variable_initialization(**data)