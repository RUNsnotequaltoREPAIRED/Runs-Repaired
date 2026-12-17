import pickle
import numpy as np
import tensorflow as tf

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.MaxPool1D/d611913b8ded628484120029f07a0b83e7750c37.p', 'rb'))
data.pop('strides', None)
tf.keras.layers.MaxPool1D(**data)