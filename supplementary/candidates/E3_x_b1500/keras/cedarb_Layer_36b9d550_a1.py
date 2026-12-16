```python
import ast
import os

os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import pickle
import numpy as np
import tensorflow

path = './tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Layer/36b9d550054df7864058dda9424e9ae5ad511257.p'
data = pickle.load(open(path, 'rb'))

if not isinstance(data, dict):
    data = {}

# Drop keyword arguments that newer Keras versions no longer accept
# (e.g. 'dynamic'), retrying until the Layer can be constructed.
for _ in range(50):
    try:
        tensorflow.keras.layers.Layer(**data)
        break
    except ValueError as e:
        msg = str(e)
        if 'Unrecognized keyword arguments