import pickle
import numpy as np
import tensorflow

if not hasattr(tensorflow.keras.backend, 'manual_variable_initialization'):
    def manual_variable_initialization(value):
        pass
    tensorflow.keras.backend.manual_variable_initialization = manual_variable_initialization

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/6ac9c969d2a1c660c242da6c3fda7eb0692d55cb.p', 'rb'))
tensorflow.keras.backend.manual_variable_initialization(**data)