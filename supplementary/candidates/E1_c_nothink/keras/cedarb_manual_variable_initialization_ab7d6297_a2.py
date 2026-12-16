import pickle
import numpy
import tensorflow
# Ensure the legacy Keras backend is loaded so manual_variable_initialization is available
try:
    from tensorflow.python.keras import backend as _k_backend
except ImportError:
    _k_backend = None
if not hasattr(tensorflow.keras.backend, 'manual_variable_initialization'):
    if _k_backend is not None and hasattr(_k_backend, 'manual_variable_initialization'):
        tensorflow.keras.backend.manual_variable_initialization = _k_backend.manual_variable_initialization
    else:
        import keras
        tensorflow.keras.backend.manual_variable_initialization = getattr(
            keras.backend, 'manual_variable_initialization',
            getattr(keras.legacy.backend, 'manual_variable_initialization', None)
        )
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/ab7d629769d46531925175d3b5ff66e4a6495741.p', 'rb'))
tensorflow.keras.backend.manual_variable_initialization(**data)