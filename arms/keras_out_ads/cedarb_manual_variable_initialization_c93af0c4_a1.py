import pickle
import numpy as np
import tensorflow

if not hasattr(tensorflow.keras.backend, 'manual_variable_initialization'):
    def manual_variable_initialization(*args, **kwargs):
        return None
    tensorflow.keras.backend.manual_variable_initialization = manual_variable_initialization

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/c93af0c485d2c47d4e8710e20191f90f8402b60c.p', 'rb'))
tensorflow.keras.backend.manual_variable_initialization(**data)