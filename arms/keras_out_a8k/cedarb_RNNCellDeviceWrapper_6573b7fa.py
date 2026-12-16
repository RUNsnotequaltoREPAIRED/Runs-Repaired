import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.nn.RNNCellDeviceWrapper/6573b7fac3e484498111881ac9404954ed0ad3ea.p', 'rb'))

cell = tensorflow.nn.rnn_cell.LSTMCell(10)
device = data.get('device', '/cpu:0')
if not isinstance(device, str):
    device = '/cpu:0'

tensorflow.nn.RNNCellDeviceWrapper(cell=cell, device=device)