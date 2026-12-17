import pickle
import numpy as np
import tensorflow as tf
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.Attention/f060d42e0fba3d92f5aaee73235b74f28a76dbb6.p', 'rb'))
data.pop('causal', None)
tf.keras.layers.Attention(**data)