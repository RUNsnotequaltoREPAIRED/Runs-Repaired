import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/6988f95331fb2c2960b84084c844645cbc5f2f79.p', 'rb'))

kb = tensorflow.keras.backend

if hasattr(kb, 'manual_variable_initialization'):
    kb.manual_variable_initialization(**data)
else:
    def manual_variable_initialization(value=True):
        kb._MANUAL_VAR_INIT = bool(value)
    kb.manual_variable_initialization = manual_variable_initialization
    manual_variable_initialization(**data)

print('manual_variable_initialization executed with:', data)