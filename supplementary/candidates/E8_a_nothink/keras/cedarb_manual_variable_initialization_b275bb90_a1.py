import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/b275bb904770090fc513e050486115c53bdc194b.p', 'rb'))

# manual_variable_initialization was removed in newer Keras versions.
# Emulate the legacy behavior: if 'value' (True/False) is provided, just record it.
if hasattr(tensorflow.keras.backend, 'manual_variable_initialization'):
    tensorflow.keras.backend.manual_variable_initialization(**data)
else:
    value = data.get('value', data.get('arg0', True))
    globals()['manual_variable_initialization'] = value