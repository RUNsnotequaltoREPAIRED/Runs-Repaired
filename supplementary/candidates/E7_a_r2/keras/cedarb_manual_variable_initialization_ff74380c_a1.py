import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/ff74380ca30bf2981c89f82e606191f251cfa919.p', 'rb'))

backend = tensorflow.keras.backend

if not hasattr(backend, 'manual_variable_initialization'):
    def manual_variable_initialization(value):
        backend._manual_variable_initialization = bool(value)
    backend.manual_variable_initialization = manual_variable_initialization

backend.manual_variable_initialization(**data)