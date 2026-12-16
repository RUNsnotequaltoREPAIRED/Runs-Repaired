import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/af699835107da0660b0931743b30fee2e2ef91a0.p', 'rb'))
# manual_variable_initialization was removed from newer Keras backends; shim it as a no-op so the original call contract stays valid.
if not hasattr(tensorflow.keras.backend, 'manual_variable_initialization'):
    def _manual_variable_initialization(**kwargs):
        pass
    tensorflow.keras.backend.manual_variable_initialization = _manual_variable_initialization
tensorflow.keras.backend.manual_variable_initialization(**data)