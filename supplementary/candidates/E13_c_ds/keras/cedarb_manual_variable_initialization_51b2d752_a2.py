import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/51b2d752a783cea41ec7fe9be92fe33f76d3d972.p', 'rb'))

# Legacy API `tf.keras.backend.manual_variable_initialization` was removed in Keras 3.
# Layout implication: manual variable initialization is no longer supported; variables
# are always initialized eagerly by the backend, so any flag setting is a no-op.
if not hasattr(tensorflow.keras.backend, 'manual_variable_initialization'):
    def _manual_variable_initialization(value=False):
        return None

    tensorflow.keras.backend.manual_variable_initialization = _manual_variable_initialization

tensorflow.keras.backend.manual_variable_initialization(**data)