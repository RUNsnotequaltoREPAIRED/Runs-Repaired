import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/9d7d2cac0f1b4ecc0d39bb223123991adddba728.p', 'rb'))
try:
    tensorflow.keras.backend.manual_variable_initialization = tensorflow.compat.v1.keras.backend.manual_variable_initialization
except AttributeError:
    tensorflow.keras.backend.manual_variable_initialization = lambda value=True: None
tensorflow.keras.backend.manual_variable_initialization(**data)