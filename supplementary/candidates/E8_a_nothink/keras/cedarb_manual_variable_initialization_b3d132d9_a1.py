import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/b3d132d9c3f10dd07aad6e6d9d1f20b4d866e6a2.p', 'rb'))


def _get_symbol(attr_name, default=None):
    obj = getattr(tensorflow.keras.backend, attr_name, None)
    if obj is not None:
        return obj
    for module_name in ("keras._tf_keras.keras.backend", "keras.backend"):
        try:
            import importlib
            module = importlib.import_module(module_name)
            obj = getattr(module, attr_name, None)
            if obj is not None:
                return obj
        except Exception:
            pass
    return default


def manual_variable_initialization(value):
    try:
        import keras._tf_keras.keras.backend as k_backend
        if hasattr(k_backend, "_MANUAL_VARIABLE_INIT"):
            k_backend._MANUAL_VARIABLE_INIT = value
        elif hasattr(k_backend, "manual_variable_initialization"):
            k_backend.manual_variable_initialization(value)
    except Exception:
        pass
    try:
        import keras.backend as legacy_backend
        if hasattr(legacy_backend, "_MANUAL_VARIABLE_INIT"):
            legacy_backend._MANUAL_VARIABLE_INIT = value
    except Exception:
        pass


manual_variable_initialization = _get_symbol("manual_variable_initialization", manual_variable_initialization)

manual_variable_initialization(**data)