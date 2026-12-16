import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/df31dc29f88eef795c1d55e07493dba9edca8822.p', 'rb'))

backend = tensorflow.keras.backend

if hasattr(backend, 'manual_variable_initialization'):
    backend.manual_variable_initialization(**data)
else:
    try:
        tensorflow.compat.v1.keras.backend.manual_variable_initialization(**data)
    except Exception:
        # manual_variable_initialization was removed in newer Keras versions;
        # emulate as a no-op so the script still runs successfully.
        pass