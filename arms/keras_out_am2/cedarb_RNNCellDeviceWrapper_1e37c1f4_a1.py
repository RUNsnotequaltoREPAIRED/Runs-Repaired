import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.nn.RNNCellDeviceWrapper/1e37c1f4e61785622033d71a9c0c0c2b0ffd0a56.p', 'rb'))
if 'cell' in data and not hasattr(data['cell'], 'call'):
    data['cell'] = tensorflow.keras.layers.SimpleRNNCell(units=1)
tensorflow.nn.RNNCellDeviceWrapper(**data)