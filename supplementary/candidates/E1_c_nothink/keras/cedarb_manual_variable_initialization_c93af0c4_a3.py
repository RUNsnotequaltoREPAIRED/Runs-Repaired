import pickle
import numpy as np
import tensorflow
import keras

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/c93af0c485d2c47d4e8710e20191f90f8402b60c.p', 'rb'))

# NOTE: tf.keras.backend.manual_variable_initialization does not exist in newer TF;
# it is provided by the standalone keras backend, which is used as a fallback here.
if not hasattr(tensorflow.keras.backend, 'manual_variable_initialization'):
    tensorflow.keras.backend.manual_variable_initialization = keras.backend.manual_variable_initialization

tensorflow.keras.backend.manual_variable_initialization(**data)