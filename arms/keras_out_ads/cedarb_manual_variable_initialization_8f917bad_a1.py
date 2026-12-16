import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/8f917baddfe936f24cfcd5f5f2abf1d94000d3b5.p', 'rb'))

backend = tensorflow.keras.backend

if not hasattr(backend, 'manual_variable_initialization'):
    def manual_variable_initialization(*args, **kwargs):
        pass
    backend.manual_variable_initialization = manual_variable_initialization

backend.manual_variable_initialization(**data)