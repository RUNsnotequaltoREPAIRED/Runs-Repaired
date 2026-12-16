import pickle
import re
import ast
import numpy as np
import tensorflow
import inspect

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AdditiveAttention/a9b65921d3216d62bd734cbb63e83362e5d47ef5.p', 'rb'))


def filter_valid_kwargs(cls, kwargs):
    """Keep only keyword arguments that the layer's __init__ explicitly accepts."""
    try:
        params = inspect.signature(cls.__init__).parameters
        valid = {
            name
            for name, p in params.items()
            if name not in ('self', 'args', 'kwargs')
            and p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD,
                           inspect.Parameter.KEYWORD_ONLY)
        }
        return {k: v for k, v in kwargs.items() if k in valid}
    except (TypeError, ValueError):
        return dict(kwargs)


filtered = filter_valid_kwargs(tensorflow.keras.layers.AdditiveAttention, data)

# Fallback: iteratively drop any kwargs Keras still reports as unrecognized.
while True:
    try:
        tensorflow.keras.layers.AdditiveAttention(**filtered)
        break
    except ValueError as e:
        match = re.search(
            r"Unrecognized keyword arguments passed to \w+: (\{.*\})", str(e)
        )
        if not match:
            raise
        bad_keys = ast.literal_eval(match.group(1))
        if not bad_keys:
            raise
        for k in bad_keys:
            filtered.pop(k, None)