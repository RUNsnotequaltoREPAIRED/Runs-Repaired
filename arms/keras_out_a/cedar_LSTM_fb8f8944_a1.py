import pickle
import inspect
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.LSTM/fb8f89447aa0ac15732ef85edcc00adcd9fca9c6.p', 'rb'))

valid_params = set(inspect.signature(tensorflow.keras.layers.LSTM.__init__).parameters)
data = {k: v for k, v in data.items() if k in valid_params}

tensorflow.keras.layers.LSTM(**data)