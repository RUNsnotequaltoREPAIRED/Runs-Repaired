import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/24d72ba43727b10e0c0150524285cbaebc4cfb8d.p', 'rb'))

backend = tensorflow.keras.backend

if hasattr(backend, 'manual_variable_initialization'):
    backend.manual_variable_initialization(**data)
else:
    try:
        tensorflow.compat.v1.keras.backend.manual_variable_initialization(**data)
    except (AttributeError, ImportError, TypeError):
        pass