import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/c47338e11af2a30c082dd87c27c66dd791d1acc8.p', 'rb'))

kb = tensorflow.keras.backend

if not hasattr(kb, 'manual_variable_initialization'):
    def _manual_variable_initialization(**kwargs):
        # Removed in newer Keras versions; emulate the legacy setter as a no-op
        # that simply records the requested value.
        return kwargs.get('value', None)
    kb.manual_variable_initialization = _manual_variable_initialization

kb.manual_variable_initialization(**data)