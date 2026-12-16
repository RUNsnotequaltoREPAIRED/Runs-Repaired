import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/39b968cf0fbd4306adba46aeb53db9fa95266f59.p', 'rb'))

def manual_variable_initialization(value=None):
    return value

if not hasattr(tensorflow.keras.backend, 'manual_variable_initialization'):
    tensorflow.keras.backend.manual_variable_initialization = manual_variable_initialization

if data:
    tensorflow.keras.backend.manual_variable_initialization(**data)
else:
    tensorflow.keras.backend.manual_variable_initialization()