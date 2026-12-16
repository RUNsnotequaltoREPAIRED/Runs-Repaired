import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.nn.RNNCellDeviceWrapper/1e37c1f4e61785622033d71a9c0c0c2b0ffd0a56.p', 'rb'))
# The 'cell' argument (a numpy.ndarray) was removed because RNNCellDeviceWrapper requires a callable RNN cell with a .call method, not an ndarray.
data.pop('cell', None)
tensorflow.nn.RNNCellDeviceWrapper(**data)