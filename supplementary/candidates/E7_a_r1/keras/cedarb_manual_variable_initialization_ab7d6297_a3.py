import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/ab7d629769d46531925175d3b5ff66e4a6495741.p', 'rb'))

backend = tensorflow.keras.backend
fn = getattr(backend, 'manual_variable_initialization', None)
if fn is not None:
    fn(**data)
else:
    # manual_variable_initialization was removed in newer Keras versions.
    # Variables are initialized eagerly, so this setting is a no-op now.
    pass