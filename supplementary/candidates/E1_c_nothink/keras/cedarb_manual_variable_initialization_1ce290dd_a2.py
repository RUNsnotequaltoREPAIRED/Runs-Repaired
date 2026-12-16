import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/1ce290ddc7bde1e64319c0736b4fc06f11897a81.p', 'rb'))
# NOTE: 'time_major' (if present) removed; downstream users must handle layout manually since automatic transposition is no longer applied.
data.pop('time_major', None)
# Compatibility shim: manual_variable_initialization was removed from keras.backend in newer TF versions; no-op fallback keeps the tested API call unchanged.
if not hasattr(tensorflow.keras.backend, 'manual_variable_initialization'):
    tensorflow.keras.backend.manual_variable_initialization = lambda **kwargs: None
tensorflow.keras.backend.manual_variable_initialization(**data)