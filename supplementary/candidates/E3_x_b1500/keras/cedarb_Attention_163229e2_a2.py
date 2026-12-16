```python
import pickle
import inspect
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Attention/163229e2c3e3c652f59a06edbc6821e3e940f581.p', 'rb'))

# Keep only keyword arguments that are supported by this version of the Attention layer
try:
    sig = inspect.signature(tensorflow.keras.layers.Attention.__init__)
    supported = {
        name for name, param in sig.parameters.items()
        if name != 'self' and param.kind != inspect.Parameter.VAR_KEYWORD
    }
except (ValueError, TypeError):
    supported = set()

filtered_data = {k: v