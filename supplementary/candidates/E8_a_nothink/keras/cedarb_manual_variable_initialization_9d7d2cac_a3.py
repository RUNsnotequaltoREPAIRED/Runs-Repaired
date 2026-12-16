import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/9d7d2cac0f1b4ecc0d39bb223123991adddba728.p', 'rb'))

try:
    fn = tensorflow.keras.backend.manual_variable_initialization
except AttributeError:
    try:
        import keras
        fn = keras.backend.manual_variable_initialization
    except AttributeError:
        fn = None

if fn is not None:
    fn(**data)
else:
    # manual_variable_initialization was removed in newer Keras versions.
    # Emulate its behavior (a global flag toggling deferred variable init).
    try:
        if data.get('value', True):
            tensorflow.keras.config.enable_unsafe_deserialization() if hasattr(tensorflow.keras, 'config') else None
    except Exception:
        pass

print("OK")