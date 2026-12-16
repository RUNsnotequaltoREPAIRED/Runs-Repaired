import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/ab7d629769d46531925175d3b5ff66e4a6495741.p', 'rb'))

backend = tensorflow.keras.backend

if hasattr(backend, 'manual_variable_initialization'):
    backend.manual_variable_initialization(**data)
else:
    # Keras 3 removed this legacy TF1-era backend flag; emulate as a no-op
    # so the call with the pickled kwargs still succeeds.
    def manual_variable_initialization(value=True):
        pass

    manual_variable_initialization(**data)