import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.nn.RNNCellDeviceWrapper/160f986d8bd9dffc16913b4080c4b89152876ad8.p', 'rb'))
if 'cell' in data and not hasattr(data['cell'], 'call'):
    data['cell'] = tensorflow.keras.layers.SimpleRNNCell(1)
tensorflow.nn.RNNCellDeviceWrapper(**data)