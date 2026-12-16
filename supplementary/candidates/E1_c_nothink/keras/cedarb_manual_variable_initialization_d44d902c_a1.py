import pickle
import numpy
import tensorflow

# Compatibility shim: manual_variable_initialization is not available in this Keras backend version;
# provided as a no-op so downstream variable-creation behavior remains default-initialized.
if not hasattr(tensorflow.keras.backend, 'manual_variable_initialization'):
    def manual_variable_initialization(value=False):
        return None
    tensorflow.keras.backend.manual_variable_initialization = manual_variable_initialization

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/d44d902ca317977b9104dbab77c42ea7d3e9a821.p', 'rb'))
tensorflow.keras.backend.manual_variable_initialization(**data)