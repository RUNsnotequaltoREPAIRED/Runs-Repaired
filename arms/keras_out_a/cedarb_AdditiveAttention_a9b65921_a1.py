import pickle
import inspect
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.AdditiveAttention/a9b65921d3216d62bd734cbb63e83362e5d47ef5.p', 'rb'))
_valid_params = {name for name, p in inspect.signature(tensorflow.keras.layers.AdditiveAttention.__init__).parameters.items() if p.kind != inspect.Parameter.VAR_KEYWORD}
data = {k: v for k, v in data.items() if k in _valid_params}
tensorflow.keras.layers.AdditiveAttention(**data)