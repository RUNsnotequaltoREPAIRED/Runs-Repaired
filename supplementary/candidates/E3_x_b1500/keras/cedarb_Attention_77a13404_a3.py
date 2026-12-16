import pickle
import numpy as np
import tensorflow
import inspect

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Attention/77a134044a12ecb9bd9b78dcfd0e936b92a5579e.p', 'rb'))

try:
    sig = inspect.signature(tensorflow.keras.layers.Attention.__init__)
    valid_params = {
        name for name, param in sig.parameters.items()
        if name != 'self' and param.kind != inspect.Parameter.VAR_KEYWORD
    }
except (TypeError, ValueError):
    valid_params = {'use_scale', 'score_mask', 'name', 'trainable', 'dtype', 'dynamic'}

filtered_data = {key: value for key, value in data.items() if key in valid_params}

tensorflow.keras.layers.Attention(**filtered_data)