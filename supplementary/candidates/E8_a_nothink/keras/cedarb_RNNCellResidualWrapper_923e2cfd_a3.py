import pickle
import numpy as np
import tensorflow
from tensorflow import keras
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.nn.RNNCellResidualWrapper/923e2cfd985926a2592882e2c928be1d65625850.p', 'rb'))
keras.layers.RNN(
    keras.layers.ResidualWrapper(keras.layers.LSTMCell(10)),
    input_shape=(None, 10)
)(np.random.rand(1, 5, 10))