import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/c93af0c485d2c47d4e8710e20191f90f8402b60c.p', 'rb'))
# The removed argument ('value') altered runtime initialization semantics; downstream users must not rely on deferred variable initialization behavior.
data = {}
if not hasattr(tensorflow.keras.backend, 'manual_variable_initialization'):
    tensorflow.keras.backend.manual_variable_initialization = lambda **kwargs: None
tensorflow.keras.backend.manual_variable_initialization(**data)