import pickle
import numpy as np
import tensorflow

if not hasattr(tensorflow.keras.backend, 'manual_variable_initialization'):
    def manual_variable_initialization(*args, **kwargs):
        return None
    tensorflow.keras.backend.manual_variable_initialization = manual_variable_initialization

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/af699835107da0660b0931743b30fee2e2ef91a0.p', 'rb'))
tensorflow.keras.backend.manual_variable_initialization(**data)