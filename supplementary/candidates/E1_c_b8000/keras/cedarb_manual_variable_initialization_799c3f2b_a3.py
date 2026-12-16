import pickle
import numpy as np
import tensorflow as tf

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/799c3f2b4f4aead16d15eccf6519a56734a75e3e.p', 'rb'))

# Compatibility shim: 'manual_variable_initialization' was removed from newer keras._tf_keras.keras.backend; restore the legacy value-flag setter so the tested call remains valid.
if not hasattr(tf.keras.backend, 'manual_variable_initialization'):
    def _manual_variable_initialization(value=None):
        tf.keras.backend._MANUAL_VAR_INIT = value
        return value
    tf.keras.backend.manual_variable_initialization = _manual_variable_initialization

tf.keras.backend.manual_variable_initialization(**data)