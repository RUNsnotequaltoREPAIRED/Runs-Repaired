import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Attention/a0e4169c3be28c557aadab458f2250e8927a03f1.p', 'rb'))
data = {k: v for k, v in data.items() if k in tensorflow.keras.layers.Attention.__init__.__code__.co_varnames}
tensorflow.keras.layers.Attention(**data)