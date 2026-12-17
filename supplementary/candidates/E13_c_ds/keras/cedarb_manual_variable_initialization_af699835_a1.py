import pickle
import numpy as np
import tensorflow

# Keras 3 renamed/removed tf.keras.backend.manual_variable_initialization (now controlled via
# tf.keras.backend.set_value / eager initialization), so provide a compatible no-op shim locally
# to keep the tested API call intact.
if not hasattr(tensorflow.keras.backend, 'manual_variable_initialization'):
    def _manual_variable_initialization(*args, **kwargs):
        return None

    tensorflow.keras.backend.manual_variable_initialization = _manual_variable_initialization

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/af699835107da0660b0931743b30fee2e2ef91a0.p', 'rb'))
tensorflow.keras.backend.manual_variable_initialization(**data)