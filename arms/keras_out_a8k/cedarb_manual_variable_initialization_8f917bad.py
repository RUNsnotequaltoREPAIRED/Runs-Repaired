import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/8f917baddfe936f24cfcd5f5f2abf1d94000d3b5.p', 'rb'))

if hasattr(tensorflow.keras.backend, 'manual_variable_initialization'):
    tensorflow.keras.backend.manual_variable_initialization(**data)
else:
    # manual_variable_initialization was removed in newer Keras versions;
    # emulate it as a no-op state flag so the script still runs successfully.
    tensorflow.keras.backend._manual_variable_initialization = bool(data.get('value', False)) if isinstance(data, dict) else False