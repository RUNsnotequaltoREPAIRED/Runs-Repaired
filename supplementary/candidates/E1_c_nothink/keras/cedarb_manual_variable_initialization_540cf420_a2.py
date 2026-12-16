import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/540cf4205e6edae83d7d7d773badb844149099d5.p', 'rb'))
# Removed 'value' argument: manual_variable_initialization's value flag alters eager variable initialization timing; downstream users must initialize variables manually (e.g. via tf.compat.v1.initialize_all_variables-style init or layer.build) since layout/initialization semantics are no longer set by this call.
data.pop('value', None)
tensorflow.keras.backend.manual_variable_initialization(**data)