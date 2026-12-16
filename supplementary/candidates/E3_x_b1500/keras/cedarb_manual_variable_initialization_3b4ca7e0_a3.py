import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/3b4ca7e03c19c6e99c6af52fa3ecc5c2d7bf032b.p', 'rb'))

backend = tensorflow.keras.backend

if hasattr(backend, 'manual_variable_initialization'):
    backend.manual_variable_initialization(**data)
else:
    def manual_variable_initialization(**kwargs):
        # Compatibility shim: manual_variable_initialization was removed
        # in newer Keras versions and no longer has any effect.
        pass
    manual_variable_initialization(**data)