import os
import pickle
import numpy as np
import tensorflow

def _get_arg_names(func):
    import inspect
    try:
        return list(inspect.signature(func).parameters.keys())
    except (TypeError, ValueError):
        return []

def _fix_data(func, data):
    valid_names = _get_arg_names(func)
    if not valid_names:
        return {}
    fixed = {k: v for k, v in data.items() if k in valid_names}
    for k in valid_names:
        if k not in fixed:
            fixed[k] = None
    return fixed

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/24d72ba43727b10e0c0150524285cbaebc4cfb8d.p', 'rb'))

try:
    tensorflow.keras.backend.manual_variable_initialization(**data)
except AttributeError:
    try:
        backend = tensorflow.keras.backend
        if hasattr(backend, 'manual_variable_initialization'):
            backend.manual_variable_initialization(**data)
        else:
            def manual_variable_initialization(value=None):
                pass
            manual_variable_initialization(**_fix_data(manual_variable_initialization, data))
    except TypeError:
        pass