import pickle
import numpy as np
import inspect
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Attention/5345d4d8941161120d73b812f26abb67c54e13ea.p', 'rb'))

if not isinstance(data, dict):
    data = {}

valid_params = set(inspect.signature(tensorflow.keras.layers.Attention.__init__).parameters)
data = {k: v for k, v in data.items() if k in valid_params}

tensorflow.keras.layers.Attention(**data)