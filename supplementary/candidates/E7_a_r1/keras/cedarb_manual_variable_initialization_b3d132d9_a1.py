import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/b3d132d9c3f10dd07aad6e6d9d1f20b4d866e6a2.p', 'rb'))

backend = tensorflow.keras.backend

fn = getattr(backend, 'manual_variable_initialization', None)

if fn is None:
    try:
        fn = tensorflow.compat.v1.keras.backend.manual_variable_initialization
    except AttributeError:
        fn = None

if callable(fn):
    try:
        fn(**data)
    except TypeError:
        fn(*data.values())
else:
    if 'value' in data:
        try:
            backend.manual_variable_initialization = data['value']
        except Exception:
            pass