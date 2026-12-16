import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/d44d902ca317977b9104dbab77c42ea7d3e9a821.p', 'rb'))

if not hasattr(tensorflow.keras.backend, 'manual_variable_initialization'):
    def manual_variable_initialization(value):
        import keras.src.backend as kbackend
        kbackend.manual_variable_initialization(bool(value))
    tensorflow.keras.backend.manual_variable_initialization = manual_variable_initialization

tensorflow.keras.backend.manual_variable_initialization(**data)