import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/4c94db62009a2c177346441d6b8fc849aab14b51.p', 'rb'))

# 'manual_variable_initialization' was removed from newer Keras backends.
# Only call it when it is available; otherwise the flag is a legacy no-op.
if hasattr(tensorflow.keras.backend, 'manual_variable_initialization'):
    tensorflow.keras.backend.manual_variable_initialization(**data)
else:
    value = data.get('value', data.get('val', False))
    tensorflow.keras.backend._MANUAL_VAR_INIT = bool(value)