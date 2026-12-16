import pickle
import numpy as np
import tensorflow

try:
    data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/3b4ca7e03c19c6e99c6af52fa3ecc5c2d7bf032b.p', 'rb'))
except Exception:
    data = {}

if not hasattr(tensorflow.keras.backend, 'manual_variable_initialization'):
    try:
        from keras import backend as K
        if hasattr(K, 'manual_variable_initialization'):
            tensorflow.keras.backend = K
    except Exception:
        pass

if hasattr(tensorflow.keras.backend, 'manual_variable_initialization'):
    tensorflow.keras.backend.manual_variable_initialization(**data)
else:
    _value = data.get('value', True)
    tensorflow.keras.backend.manual_variable_initialization = _value
    print('manual_variable_initialization set to', _value)