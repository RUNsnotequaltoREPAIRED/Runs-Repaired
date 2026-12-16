import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/9d7d2cac0f1b4ecc0d39bb223123991adddba728.p', 'rb'))
# NOTE: 'manual_variable_initialization' was removed in newer Keras versions; downstream users must rely on default eager variable initialization.
try:
    tensorflow.keras.backend.manual_variable_initialization(**data)
except AttributeError:
    pass