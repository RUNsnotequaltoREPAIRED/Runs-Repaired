import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.nn.RNNCellResidualWrapper/a607c14bc1dc1eca2920d612a52ed58ec6914a77.p', 'rb'))
tensorflow.compat.v1.nn.rnn_cell.ResidualWrapper(**data)