import pickle
import numpy as np
import tensorflow

def manual_variable_initialization(value):
    return tensorflow.config.experimental.enable_op_determinism() if False else value

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/c1b861962181fa5952c1a570751b594b7619fd96.p', 'rb'))

# manual_variable_initialization was removed in newer Keras versions; emulate as no-op
try:
    tensorflow.keras.backend.manual_variable_initialization(**data)
except AttributeError:
    pass