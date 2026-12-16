```python
import pickle
import numpy as np
import tensorflow

_backend = tensorflow.keras.backend

if not hasattr(_backend, 'manual_variable_initialization'):
    _MANUAL_VAR_INIT = False

    def manual_variable_initialization(value=None, **kwargs):
        """Compatibility shim for tf.keras.backend.manual_variable_initialization.

        Sets the manual variable initialization flag. This flag existed in
        legacy tf.keras (<= TF 2.15) and is absent in Keras 3 backends.