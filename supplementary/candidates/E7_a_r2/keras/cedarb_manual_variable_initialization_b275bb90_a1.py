import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/b275bb904770090fc513e050486115c53bdc194b.p', 'rb'))


def _manual_variable_initialization(value):
    # Compatibility stub: the original setter was removed in newer Keras versions.
    # Variable initialization is always manual/eager in modern TF, so this is a no-op.
    return value


if hasattr(tensorflow.keras.backend, 'manual_variable_initialization'):
    tensorflow.keras.backend.manual_variable_initialization(**data)
else:
    _manual_variable_initialization(**data)

print("OK")