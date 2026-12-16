import pickle
import numpy as np
import tensorflow

if not hasattr(tensorflow.keras.backend, 'manual_variable_initialization'):
    def manual_variable_initialization(value):
        return None
    tensorflow.keras.backend.manual_variable_initialization = manual_variable_initialization

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/c1b861962181fa5952c1a570751b594b7619fd96.p', 'rb'))
tensorflow.keras.backend.manual_variable_initialization(**data)