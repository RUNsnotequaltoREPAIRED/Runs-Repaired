import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/ab7d629769d46531925175d3b5ff66e4a6495741.p', 'rb'))

manual_variable_initialization = getattr(
    tensorflow.keras.backend,
    'manual_variable_initialization',
    lambda **kwargs: None,
)
manual_variable_initialization(**data)