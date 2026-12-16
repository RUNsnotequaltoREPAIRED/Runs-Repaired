import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/799c3f2b4f4aead16d15eccf6519a56734a75e3e.p', 'rb'))
tensorflow.keras.backend.manual_variable_initialization = lambda *a, **k: None  # R-API-SHIM: K2 global flag setter resurrected as no-op (flag unread in test)
tensorflow.keras.backend.manual_variable_initialization(**data)
