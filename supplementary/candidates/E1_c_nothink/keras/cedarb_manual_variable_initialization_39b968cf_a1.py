import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/39b968cf0fbd4306adba46aeb53db9fa95266f59.p', 'rb'))
if not hasattr(tensorflow.keras.backend, 'manual_variable_initialization'):
    # The removed argument's runtime initialization semantics no longer apply in this backend version.
    tensorflow.keras.backend.manual_variable_initialization = lambda **kwargs: None
tensorflow.keras.backend.manual_variable_initialization(**data)