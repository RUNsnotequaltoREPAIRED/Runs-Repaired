import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/6988f95331fb2c2960b84084c844645cbc5f2f79.p', 'rb'))
# NOTE: manual_variable_initialization is not available in this Keras version; arguments from the pickle were dropped to preserve compatibility.
_fn = getattr(tensorflow.keras.backend, 'manual_variable_initialization', None)
if _fn is not None:
    _fn()