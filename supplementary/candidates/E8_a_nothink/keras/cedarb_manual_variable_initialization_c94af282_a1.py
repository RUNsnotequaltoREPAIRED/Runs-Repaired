import pickle
import numpy as np
import tensorflow

try:
    fn = tensorflow.keras.backend.manual_variable_initialization
except AttributeError:
    fn = getattr(tensorflow.compat.v1.keras.backend, "manual_variable_initialization", None)
    if fn is None:
        def fn(value=None):
            # no-op fallback for Keras versions where this flag was removed
            return None

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/c94af282f48a3988f9bc3a067d039159b48c858c.p', 'rb'))
fn(**data)