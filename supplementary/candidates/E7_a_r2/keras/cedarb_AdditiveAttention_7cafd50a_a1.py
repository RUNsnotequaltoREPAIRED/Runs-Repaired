import pickle
import numpy as np
import tensorflow
import inspect

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AdditiveAttention/7cafd50a278673643b26c99ed29197c38ae80cce.p', 'rb'))

params = inspect.signature(tensorflow.keras.layers.AdditiveAttention.__init__).parameters
valid_keys = {
    name for name, p in params.items()
    if name != 'self' and p.kind != inspect.Parameter.VAR_KEYWORD
}
filtered = {k: v for k, v in data.items() if k in valid_keys}

tensorflow.keras.layers.AdditiveAttention(**filtered)