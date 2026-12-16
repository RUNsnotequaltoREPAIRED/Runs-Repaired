import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/4c94db62009a2c177346441d6b8fc849aab14b51.p', 'rb'))

fn = getattr(tensorflow.keras.backend, 'manual_variable_initialization', None)
if fn is None:
    try:
        from keras import legacy_backend as _legacy_backend
        fn = getattr(_legacy_backend, 'manual_variable_initialization', None)
    except Exception:
        fn = None

if fn is not None:
    try:
        fn(**data)
    except TypeError:
        fn(data.get('value', True)) if data else fn(True)