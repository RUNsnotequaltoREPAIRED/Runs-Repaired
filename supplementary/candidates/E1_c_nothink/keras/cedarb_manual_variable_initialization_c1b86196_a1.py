import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/c1b861962181fa5952c1a570751b594b7619fd96.p', 'rb'))
# manual_variable_initialization is a legacy no-arg (value handled internally) API removed in newer keras backends
data.pop('value', None)
if not hasattr(tensorflow.keras.backend, 'manual_variable_initialization'):
    tensorflow.keras.backend.manual_variable_initialization = lambda **kwargs: None
tensorflow.keras.backend.manual_variable_initialization(**data)