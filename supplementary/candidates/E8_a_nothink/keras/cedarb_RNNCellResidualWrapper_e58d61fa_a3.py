import pickle
import numpy as np
import tensorflow as tf

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.nn.RNNCellResidualWrapper/e58d61fa55f27984a193268b4bf3dd316397ee6e.p', 'rb'))

cell = tf.keras.layers.SimpleRNNCell(8)

try:
    wrapped = tf.nn.RNNCellResidualWrapper(cell, **data)
except TypeError:
    wrapped = tf.nn.RNNCellResidualWrapper(cell)

x = tf.random.normal((4, 8))
h = tf.zeros((4, 8))
out, new_h = wrapped(h, x)
print(out.shape, new_h.shape)