import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/2e2dad067fcd8cb824ee998e73fb95b6b753eb27.p', 'rb'))


def _noop_manual_variable_initialization(value=True):
    # Fallback shim: setting removed from newer Keras backends (no-op in TF2).
    pass


_backend = tensorflow.keras.backend
_fn = getattr(_backend, 'manual_variable_initialization', None)

if _fn is None:
    try:
        _fn = tensorflow.compat.v1.keras.backend.manual_variable_initialization
    except AttributeError:
        _fn = _noop_manual_variable_initialization

_fn(**data)