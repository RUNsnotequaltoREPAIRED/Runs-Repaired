import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/3b4ca7e03c19c6e99c6af52fa3ecc5c2d7bf032b.p', 'rb'))
if hasattr(tensorflow.keras.backend, 'manual_variable_initialization'):
    tensorflow.keras.backend.manual_variable_initialization(**data)
else:
    tensorflow.keras.backend.manual_variable_initialization = bool(data.get('value', True))