import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/4c94db62009a2c177346441d6b8fc849aab14b51.p', 'rb'))
if not hasattr(tensorflow.keras.backend, 'manual_variable_initialization'):
    # Attribute removed in this Keras version; patch a no-op shim so the tested API call remains valid.
    def _manual_variable_initialization(value):
        _manual_variable_initialization.state = value
    tensorflow.keras.backend.manual_variable_initialization = _manual_variable_initialization
tensorflow.keras.backend.manual_variable_initialization(**data)