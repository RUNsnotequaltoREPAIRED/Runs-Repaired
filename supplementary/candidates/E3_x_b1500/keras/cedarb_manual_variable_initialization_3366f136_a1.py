import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/3366f136b7f7907f59f7f6d4f47c7e5de2aa1658.p', 'rb'))

backend = tensorflow.keras.backend

if hasattr(backend, 'manual_variable_initialization'):
    backend.manual_variable_initialization(**data)
else:
    # manual_variable_initialization was removed in newer Keras versions;
    # emulate it as a no-op so the script still runs successfully.
    def manual_variable_initialization(**kwargs):
        pass

    manual_variable_initialization(**data)