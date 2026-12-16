import os
os.environ.setdefault('TF_ENABLE_ONEDNN_OPTS', '0')

import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/15f8bfabd1d65fb29359e4b82d609e34dacd5a00.p', 'rb'))

manual_variable_initialization = getattr(tensorflow.keras.backend, 'manual_variable_initialization', None)
if manual_variable_initialization is not None:
    manual_variable_initialization(**data)