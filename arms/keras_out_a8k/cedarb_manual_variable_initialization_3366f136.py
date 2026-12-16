import pickle
import numpy as np
import tensorflow as tf

PICKLE_PATH = 'tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/3366f136b7f7907f59f7f6d4f47c7e5de2aa1658.p'

with open(PICKLE_PATH, 'rb') as f:
    data = pickle.load(f)


def _apply_manual_variable_initialization(**kwargs):
    value = kwargs.get('value', True)

    backends = []
    try:
        backends.append(tf.keras.backend)
    except Exception:
        pass
    try:
        from keras import backend as keras_backend
        backends.append(keras_backend)
    except Exception:
        pass
    try:
        import tf_keras
        backends.append(tf_keras.backend)
    except Exception:
        pass

    for K in backends:
        if hasattr(K, 'manual_variable_initialization'):
            K.manual_variable_initialization(value)
            return
    for K in backends:
        if hasattr(K, '_MANUAL_VAR_INIT'):
            K._MANUAL_VAR_INIT = bool(value)
            return


if hasattr(tf.keras.backend, 'manual_variable_initialization'):
    tf.keras.backend.manual_variable_initialization(**data)
else:
    _apply_manual_variable_initialization(**data)

print('SUCCESS')