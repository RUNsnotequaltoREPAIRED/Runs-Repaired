import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/8f917baddfe936f24cfcd5f5f2abf1d94000d3b5.p', 'rb'))
# Removed 'value' argument: manual_variable_initialization's state-setting argument is unsupported in this backend; variable initialization behavior now defaults to automatic initialization at layer build time.
data.pop('value', None)
tensorflow.keras.backend.manual_variable_initialization(**data)