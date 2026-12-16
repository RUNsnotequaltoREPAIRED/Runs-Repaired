import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/85305cbf695b0254cd6b6bebb534bc8b3c91930d.p', 'rb'))

if not hasattr(tensorflow.keras.backend, 'manual_variable_initialization'):
    def manual_variable_initialization(value=None):
        return None
    tensorflow.keras.backend.manual_variable_initialization = manual_variable_initialization

tensorflow.keras.backend.manual_variable_initialization(**data)