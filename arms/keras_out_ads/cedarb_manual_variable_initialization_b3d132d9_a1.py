import pickle
import numpy as np
import tensorflow

if not hasattr(tensorflow.keras.backend, 'manual_variable_initialization'):
    def _manual_variable_initialization(*args, **kwargs):
        return None
    tensorflow.keras.backend.manual_variable_initialization = _manual_variable_initialization

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/b3d132d9c3f10dd07aad6e6d9d1f20b4d866e6a2.p', 'rb'))
tensorflow.keras.backend.manual_variable_initialization(**data)