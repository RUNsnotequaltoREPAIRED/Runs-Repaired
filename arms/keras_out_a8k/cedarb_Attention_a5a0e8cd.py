import pickle
import inspect
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Attention/a5a0e8cde02a50c312e63fe8611ace8573e55001.p', 'rb'))

valid_kwargs = set()
sig = inspect.signature(tensorflow.keras.layers.Attention.__init__)
for name, param in sig.parameters.items():
    if name == 'self':
        continue
    if param.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY):
        valid_kwargs.add(name)

data = {k: v for k, v in data.items() if k in valid_kwargs}

tensorflow.keras.layers.Attention(**data)