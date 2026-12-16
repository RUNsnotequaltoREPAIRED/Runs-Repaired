import pickle
import inspect
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AdditiveAttention/7cafd50a278673643b26c99ed29197c38ae80cce.p', 'rb'))

sig = inspect.signature(tensorflow.keras.layers.AdditiveAttention.__init__)
valid_params = {
    name
    for name, param in sig.parameters.items()
    if param.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
}
filtered_data = {k: v for k, v in data.items() if k in valid_params}

tensorflow.keras.layers.AdditiveAttention(**filtered_data)