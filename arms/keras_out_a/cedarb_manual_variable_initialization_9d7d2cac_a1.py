import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/9d7d2cac0f1b4ecc0d39bb223123991adddba728.p', 'rb'))

# Resolve manual_variable_initialization across TF/Keras versions
fn = getattr(tensorflow.keras.backend, 'manual_variable_initialization', None)

if fn is None:
    try:
        import tf_keras
        fn = getattr(tf_keras.backend, 'manual_variable_initialization', None)
    except Exception:
        fn = None

if fn is None:
    try:
        from tensorflow.compat.v1 import keras as _v1_keras
        fn = getattr(_v1_keras.backend, 'manual_variable_initialization', None)
    except Exception:
        fn = None

if fn is None:
    try:
        import keras
        fn = getattr(keras.backend, 'manual_variable_initialization', None)
    except Exception:
        fn = None

if callable(fn):
    fn(**data)
else:
    # Legacy Keras flag setter no longer exists in Keras 3;
    # set the legacy flag if present, otherwise it is a harmless no-op.
    backend_mod = tensorflow.keras.backend
    for flag_name in ('_MANUAL_VAR_INIT',):
        if hasattr(backend_mod, flag_name) and isinstance(data, dict):
            for key, value in data.items():
                setattr(backend_mod, flag_name, bool(value))