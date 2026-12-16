import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/b275bb904770090fc513e050486115c53bdc194b.p', 'rb'))

backend = tensorflow.keras.backend

fn = getattr(backend, 'manual_variable_initialization', None)
if callable(fn):
    fn(**data)
else:
    # Legacy API removed in newer Keras versions; emulate via internal flag if available.
    try:
        if hasattr(backend, '_MANUAL_VARIABLE_INIT') and data:
            backend._MANUAL_VARIABLE_INIT = bool(list(data.values())[0])
    except Exception:
        pass