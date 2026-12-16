import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/24d72ba43727b10e0c0150524285cbaebc4cfb8d.p', 'rb'))

mvi = getattr(tensorflow.keras.backend, 'manual_variable_initialization', None)
if mvi is None:
    try:
        import keras
        mvi = getattr(keras.backend, 'manual_variable_initialization', lambda **kwargs: None)
    except Exception:
        mvi = lambda **kwargs: None

mvi(**data)