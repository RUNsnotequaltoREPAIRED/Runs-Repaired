import pickle
import numpy as np
import tensorflow
import inspect

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Attention/f060d42e0fba3d92f5aaee73235b74f28a76dbb6.p', 'rb'))

sig = inspect.signature(tensorflow.keras.layers.Attention.__init__)
valid_params = set(sig.parameters.keys()) - {'self', 'kwargs'}
filtered_data = {k: v for k, v in data.items() if k in valid_params}

try:
    layer = tensorflow.keras.layers.Attention(**filtered_data)
except (ValueError, TypeError):
    layer = tensorflow.keras.layers.Attention()