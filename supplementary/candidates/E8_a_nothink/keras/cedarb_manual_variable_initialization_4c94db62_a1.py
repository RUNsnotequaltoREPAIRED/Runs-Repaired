import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/4c94db62009a2c177346441d6b8fc849aab14b51.p', 'rb'))

if hasattr(tensorflow.keras.backend, 'manual_variable_initialization'):
    tensorflow.keras.backend.manual_variable_initialization(**data)
else:
    # manual_variable_initialization was removed in newer Keras versions.
    # Simulate its behavior as a no-op (variables are initialized eagerly).
    pass

print("OK")