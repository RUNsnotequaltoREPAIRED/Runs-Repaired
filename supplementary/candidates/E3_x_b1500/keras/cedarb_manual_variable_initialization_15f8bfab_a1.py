import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/15f8bfabd1d65fb29359e4b82d609e34dacd5a00.p', 'rb'))

try:
    tensorflow.keras.backend.manual_variable_initialization(**data)
except AttributeError:
    # 'manual_variable_initialization' was removed from the Keras 3 backend API.
    # Fall back to the legacy compat.v1 Keras backend if available, otherwise no-op.
    try:
        tensorflow.compat.v1.keras.backend.manual_variable_initialization(**data)
    except Exception:
        pass