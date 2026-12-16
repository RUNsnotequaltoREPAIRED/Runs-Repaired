import pickle
import tensorflow as tf
from tensorflow import keras

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.nn.RNNCellResidualWrapper/941cf2252fdeae45dfc45076b8de74c491ca175a.p', 'rb'))

cell = keras.layers.SimpleRNNCell(10)
wrapped = tf.nn.RNNCellResidualWrapper(cell, **data)
print(wrapped)