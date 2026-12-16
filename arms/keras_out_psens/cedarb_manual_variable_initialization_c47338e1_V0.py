import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/c47338e11af2a30c082dd87c27c66dd791d1acc8.p', 'rb'))

if hasattr(tensorflow.keras.backend, 'manual_variable_initialization'):
    tensorflow.keras.backend.manual_variable_initialization(**data)
else:
    # Emulate the removed legacy backend flag setter
    value = data.get('value', False)
    tensorflow.keras.backend._MANUAL_VAR_INIT = value
    tensorflow.keras.backend.manual_variable_initialization = lambda value=False: setattr(
        tensorflow.keras.backend, '_MANUAL_VAR_INIT', value)