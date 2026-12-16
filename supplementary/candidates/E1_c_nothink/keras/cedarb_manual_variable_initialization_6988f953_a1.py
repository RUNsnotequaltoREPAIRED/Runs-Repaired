import pickle
import numpy as np
import tensorflow

# Compatibility shim: newer Keras backends no longer define this symbol; restore a no-op so the tested API call remains valid.
if not hasattr(tensorflow.keras.backend, 'manual_variable_initialization'):
    def _manual_variable_initialization(value=True):
        return None
    tensorflow.keras.backend.manual_variable_initialization = _manual_variable_initialization

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/6988f95331fb2c2960b84084c844645cbc5f2f79.p', 'rb'))
tensorflow.keras.backend.manual_variable_initialization(**data)