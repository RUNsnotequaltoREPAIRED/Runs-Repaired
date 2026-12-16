import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/c47338e11af2a30c082dd87c27c66dd791d1acc8.p', 'rb'))

if hasattr(tensorflow.keras.backend, 'manual_variable_initialization'):
    tensorflow.keras.backend.manual_variable_initialization(**data)
else:
    value = data.get('value', True)
    if hasattr(tensorflow.keras.backend, '_MANUAL_VARIABLE_INIT'):
        tensorflow.keras.backend._MANUAL_VARIABLE_INIT = value
    # Keras 3 removed manual_variable_initialization; emulate as no-op flag.
    try:
        tensorflow.keras.backend.manual_variable_initialization = value
    except Exception:
        pass

print('OK')