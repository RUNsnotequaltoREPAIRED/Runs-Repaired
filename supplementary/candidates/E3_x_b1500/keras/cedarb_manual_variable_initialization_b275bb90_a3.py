import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/b275bb904770090fc513e050486115c53bdc194b.p', 'rb'))

if hasattr(tensorflow.keras.backend, 'manual_variable_initialization'):
    tensorflow.keras.backend.manual_variable_initialization(**data)
else:
    # API removed in newer Keras versions: emulate legacy behavior safely
    value = data.get('value', False) if isinstance(data, dict) else False
    try:
        tensorflow.keras.backend._MANUAL_VAR_INIT = value
    except Exception:
        pass