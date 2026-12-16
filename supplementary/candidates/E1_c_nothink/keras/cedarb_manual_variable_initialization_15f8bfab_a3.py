import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/15f8bfabd1d65fb29359e4b82d609e34dacd5a00.p', 'rb'))
# NOTE: manual_variable_initialization's flag argument removed; variables will be initialized eagerly at creation, so no lazy-init layout semantics apply downstream.
for k in list(data.keys()):
    data.pop(k)
tf.keras.backend.manual_variable_initialization(**data)