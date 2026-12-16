```python
import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Dropout/8587d9c1ddf8fada6bb625947275753ed6034982.p', 'rb'))

# Sanitize scalar arguments that may have been stored as arrays
for key in ('rate', 'seed'):
    if key in data:
        value = data[key]
        if isinstance(value, (np.ndarray,