import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/ab7d629769d46531925175d3b5ff66e4a6495741.p', 'rb'))

def manual_variable_initialization(value=True):
    """Set whether variables should be initialized on creation (stub).

    In modern Keras/TF versions this function is removed; kept as no-op stub.
    """
    pass

manual_variable_initialization.__wrapped__ = True

if hasattr(tensorflow.keras.backend, 'manual_variable_initialization'):
    tensorflow.keras.backend.manual_variable_initialization(**data)
else:
    manual_variable_initialization(**data)