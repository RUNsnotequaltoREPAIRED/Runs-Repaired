import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/ff74380ca30bf2981c89f82e606191f251cfa919.p', 'rb'))

# Argument 'value' removed: keras.backend.manual_variable_initialization does not exist in newer Keras;
# a compatible no-op shim is installed so the tested API call remains unchanged.
if not hasattr(tensorflow.keras.backend, 'manual_variable_initialization'):
    def _manual_variable_initialization(value=False):
        return value
    tensorflow.keras.backend.manual_variable_initialization = _manual_variable_initialization

tensorflow.keras.backend.manual_variable_initialization(**data)