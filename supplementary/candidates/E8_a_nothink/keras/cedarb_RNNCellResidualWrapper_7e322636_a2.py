import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.nn.RNNCellResidualWrapper/7e3226366044f849f9280673dfd9262391227a79.p', 'rb'))
from tensorflow.compat.v1.nn.rnn_cell import ResidualWrapper, DeviceWrapper
data['cell'] = ResidualWrapper(**data)
tensorflow.nn.RNNCellResidualWrapper(**data)