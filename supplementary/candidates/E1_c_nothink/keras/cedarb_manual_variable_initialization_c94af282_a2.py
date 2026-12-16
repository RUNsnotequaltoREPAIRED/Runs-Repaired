import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/c94af282f48a3988f9bc3a067d039159b48c858c.p', 'rb'))
# NOTE: removed argument 'value'; manual variable initialization now uses the default (False), so variables are initialized eagerly at creation time.
tensorflow.keras.backend.manual_variable_initialization()