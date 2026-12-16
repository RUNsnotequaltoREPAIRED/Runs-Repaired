import pickle
import numpy as np
import tensorflow as tf

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.nn.RNNCellDeviceWrapper/64ea64cc4c81b547cbf37b841dc2f4f06c73732d.p', 'rb'))

if not isinstance(data, dict):
    data = {}

cell = data.get('cell')
if not hasattr(cell, 'call'):
    cell = tf.keras.layers.SimpleRNNCell(3)

data['cell'] = cell
data.pop('device', None)

wrapper = tf.nn.RNNCellDeviceWrapper(cell=cell, device='/cpu:0')
print(wrapper)