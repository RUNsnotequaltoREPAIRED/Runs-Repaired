import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/85305cbf695b0254cd6b6bebb534bc8b3c91930d.p', 'rb'))
if hasattr(tensorflow.keras.backend, 'manual_variable_initialization'):
    tensorflow.keras.backend.manual_variable_initialization(**data)
else:
    tensorflow.keras.backend.manual_variable_initialization = getattr(data, 'get', lambda k, d=None: d)(**{}) if False else None
    import tensorflow.python.keras.backend as _bk
    if hasattr(_bk, 'manual_variable_initialization'):
        _bk.manual_variable_initialization(**data)
    else:
        tensorflow.keras.backend._MANUAL_VARIABLE_INIT = data.get('value', data) if isinstance(data, dict) else data