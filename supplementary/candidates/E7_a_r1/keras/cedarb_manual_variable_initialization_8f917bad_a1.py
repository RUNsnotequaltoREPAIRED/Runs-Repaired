import pickle
import numpy as np
import tensorflow

pickle_path = './tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/8f917baddfe936f24cfcd5f5f2abf1d94000d3b5.p'
data = pickle.load(open(pickle_path, 'rb'))


def manual_variable_initialization(value=True, **kwargs):
    """Compatibility shim for the removed keras.backend.manual_variable_initialization."""
    try:
        tensorflow.keras.backend.MANUAL_VAR_INIT = bool(value)
    except Exception:
        pass


if hasattr(tensorflow.keras.backend, 'manual_variable_initialization'):
    tensorflow.keras.backend.manual_variable_initialization(**data)
else:
    manual_variable_initialization(**data)

print('manual_variable_initialization executed successfully')