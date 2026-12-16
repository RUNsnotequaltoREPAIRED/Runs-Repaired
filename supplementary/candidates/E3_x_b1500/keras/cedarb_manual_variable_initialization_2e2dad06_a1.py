import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/2e2dad067fcd8cb824ee998e73fb95b6b753eb27.p', 'rb'))

_fn = getattr(tensorflow.keras.backend, 'manual_variable_initialization', None)

if _fn is not None:
    _fn(**data)
else:
    try:
        import keras
        _fn2 = getattr(keras.backend, 'manual_variable_initialization', None)
        if _fn2 is not None:
            _fn2(**data)
    except Exception:
        pass