import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Attention/77a134044a12ecb9bd9b78dcfd0e936b92a5579e.p', 'rb'))
data = {k: v for k, v in data.items() if k in tensorflow.keras.layers.Attention.__init__.__code__.co_varnames}
tensorflow.keras.layers.Attention(**data)