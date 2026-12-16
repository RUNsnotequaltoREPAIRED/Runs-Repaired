import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/b275bb904770090fc513e050486115c53bdc194b.p', 'rb'))

if hasattr(tensorflow.keras.backend, 'manual_variable_initialization'):
    tensorflow.keras.backend.manual_variable_initialization(**data)
else:
    # Keras 3 removed manual_variable_initialization from the backend;
    # emulate the old behavior by storing the flag on the backend module.
    tensorflow.keras.backend.manual_variable_initialization = bool(data.get('value', False))