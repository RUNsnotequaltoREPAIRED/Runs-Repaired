```python
import pickle
import numpy as np
import tensorflow

data = pickle.load(
    open('./tools/cedar_corpus/generated_input/args/tensorflow/'
         '2.1.0/tf.keras.backend.manual_variable_initialization/'
         '39b968cf0fbd4306adba46aeb53db9fa95266f59.p', 'rb'))

backend = tensorflow.keras.backend

if hasattr(backend, 'manual_variable_initialization'):
    # Original API is available (legacy tf.keras backend).
    backend.manual_variable_initialization(**data)
else:
    # Keras 3 removed manual_variable_initialization from the backend.
    # Emulate the original behavior: set the flag and return the previous value.
    if isinstance(data, dict):
        value = data.get('value', True)
    else: