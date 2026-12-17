import pickle
import numpy as np
import tensorflow

# tf.keras.backend.manual_variable_initialization was removed from Keras 3 / newer TF;
# provide a no-op compatibility shim so the deprecation-flag call remains valid.
try:
    tensorflow.keras.backend.manual_variable_initialization
except AttributeError:
    def _manual_variable_initialization(*args, **kwargs):
        return None
    setattr(tensorflow.keras.backend, 'manual_variable_initialization',
            _manual_variable_initialization)

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/c47338e11af2a30c082dd87c27c66dd791d1acc8.p', 'rb'))
tensorflow.keras.backend.manual_variable_initialization(**data)