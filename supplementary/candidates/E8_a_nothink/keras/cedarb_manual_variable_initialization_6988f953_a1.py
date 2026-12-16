import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/6988f95331fb2c2960b84084c844645cbc5f2f79.p', 'rb'))

if not hasattr(tensorflow.keras.backend, "manual_variable_initialization"):
    _flag = [False]

    def _set(value):
        _flag[0] = bool(value)

    def _get():
        return _flag[0]

    tensorflow.keras.backend.manual_variable_initialization = _set

if not hasattr(tensorflow.keras.backend, "get_manual_variable_initialization"):
    tensorflow.keras.backend.get_manual_variable_initialization = _get

tensorflow.keras.backend.manual_variable_initialization(**data)
print("manual_variable_initialization set to", tensorflow.keras.backend.get_manual_variable_initialization())