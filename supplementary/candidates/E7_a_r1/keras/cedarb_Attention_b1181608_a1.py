import pickle
import numpy as np
import tensorflow
import inspect

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Attention/b1181608454321c6dc93a1fd451cdffa97c51a3b.p', 'rb'))

if isinstance(data, dict):
    valid_params = set(inspect.signature(tensorflow.keras.layers.Attention.__init__).parameters.keys())
    data = {k: v for k, v in data.items() if k in valid_params}

tensorflow.keras.layers.Attention(**data)