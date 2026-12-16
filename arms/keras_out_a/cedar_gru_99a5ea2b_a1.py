import pickle
import inspect
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.GRU/99a5ea2b07f3d0cea844373915fc46534a40ad01.p', 'rb'))
valid_params = set(inspect.signature(tensorflow.keras.layers.GRU.__init__).parameters.keys())
data = {k: v for k, v in data.items() if k in valid_params}
tensorflow.keras.layers.GRU(**data)