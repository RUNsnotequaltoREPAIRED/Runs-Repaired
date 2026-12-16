import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/540cf4205e6edae83d7d7d773badb844149099d5.p', 'rb'))

backend = tensorflow.keras.backend

if hasattr(backend, 'manual_variable_initialization'):
    backend.manual_variable_initialization(**data)
else:
    # manual_variable_initialization was a TF1 graph-mode flag.
    # In modern Keras (eager execution) it has no effect, so emulate it as a no-op.
    def manual_variable_initialization(value=True):
        pass

    manual_variable_initialization(**data)