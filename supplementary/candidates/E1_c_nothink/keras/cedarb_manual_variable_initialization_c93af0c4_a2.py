import pickle
import numpy
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/c93af0c485d2c47d4e8710e20191f90f8402b60c.p', 'rb'))
# manual_variable_initialization no longer exists in keras._tf_keras.keras.backend; the 'value' argument it controlled was removed
if hasattr(tensorflow.keras.backend, 'manual_variable_initialization'):
    tensorflow.keras.backend.manual_variable_initialization(**data)
else:
    # NOTE: argument 'value' removed; default eager initialization behavior applies for downstream users
    tensorflow.compat.v1.keras.backend.manual_variable_initialization(**data)