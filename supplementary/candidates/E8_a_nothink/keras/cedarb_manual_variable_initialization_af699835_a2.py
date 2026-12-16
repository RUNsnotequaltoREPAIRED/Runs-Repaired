import pickle
import numpy as np
import tensorflow
from tensorflow.keras import backend as K


def manual_variable_initialization(value):
    value = np.asarray(value)
    if value.size > 1:
        value = value.ravel()[0]
    K._MANUAL_VARIABLE_INIT = bool(value)
    return None


K.manual_variable_initialization = manual_variable_initialization

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/af699835107da0660b0931743b30fee2e2ef91a0.p', 'rb'))
manual_variable_initialization(**data)