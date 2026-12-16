import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/6ac9c969d2a1c660c242da6c3fda7eb0692d55cb.p', 'rb'))

# NOTE: In this Keras version, backend.manual_variable_initialization is unavailable;
# the 'value' argument (which toggled manual variable initialization) has no effect here.
if hasattr(tensorflow.keras.backend, 'manual_variable_initialization'):
    tensorflow.keras.backend.manual_variable_initialization(**data)