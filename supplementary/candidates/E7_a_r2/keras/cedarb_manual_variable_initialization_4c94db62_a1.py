import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/4c94db62009a2c177346441d6b8fc849aab14b51.p', 'rb'))

_fn = getattr(tensorflow.keras.backend, 'manual_variable_initialization', None)
if _fn is not None:
    _fn(**data)
# NOTE: `manual_variable_initialization` was removed in newer Keras versions
# (Keras 3 / keras._tf_keras). It was only meaningful for TF1 graph sessions;
# in eager execution variables are always initialized on creation, so the call
# is a safe no-op when the function is unavailable.