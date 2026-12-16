import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/c93af0c485d2c47d4e8710e20191f90f8402b60c.p', 'rb'))


def _coerce_to_bool(value):
    if isinstance(value, np.ndarray):
        if value.size == 1:
            return bool(value.reshape(-1)[0])
        return bool(np.all(value))
    if isinstance(value, (list, tuple)):
        arr = np.asarray(value)
        if arr.size == 1:
            return bool(arr.reshape(-1)[0])
        return bool(np.all(arr))
    return bool(value)


if 'value' in data:
    data['value'] = _coerce_to_bool(data['value'])

tensorflow.keras.backend.manual_variable_initialization(**data)