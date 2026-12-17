```python
import pickle
import types
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.experimental.preprocessing.Normalization/bf21a9e8fbc5a3846fb05b4fa0859e0917b2202f.p', 'rb'))

# Compatibility shim: newer TF/Keras removed the `layers.experimental.preprocessing`
# namespace, so re-expose it here to keep the original API call (unchanged) working.
_layers = tensorflow.keras.layers
if not hasattr(_layers, 'experimental'):
    _experimental = types.ModuleType('experimental')
    _preprocessing = types.ModuleType('experimental.preprocessing')
    for _name in dir