import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/1ce290ddc7bde1e64319c0736b4fc06f11897a81.p', 'rb'))

try:
    tensorflow.keras.backend.manual_variable_initialization(**data)
except AttributeError:
    try:
        import keras.backend as K
        K.manual_variable_initialization(**data)
    except AttributeError:
        # manual_variable_initialization is not available in newer Keras versions.
        # The flag only affected deferred variable initialization at graph build time,
        # which no longer applies in eager execution. No-op fallback.
        pass