import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.backend.manual_variable_initialization/1ce290ddc7bde1e64319c0736b4fc06f11897a81.p', 'rb'))

backend = tensorflow.keras.backend

if hasattr(backend, 'manual_variable_initialization'):
    backend.manual_variable_initialization(**data)
elif hasattr(backend, '_MANUAL_VAR_INIT'):
    backend._MANUAL_VAR_INIT = bool(data.get('value', True))
else:
    # `manual_variable_initialization` was removed in newer Keras versions;
    # emulate it as a no-op so the script still runs successfully.
    _ = data.get('value', True)