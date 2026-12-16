import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.nn.RNNCellDeviceWrapper/1e37c1f4e61785622033d71a9c0c0c2b0ffd0a56.p', 'rb'))
data.pop('cell', None)
# Note: removing 'cell' means the wrapper no longer receives the RNN cell (numpy.ndarray) to place on a device; downstream users must supply a valid RNN cell.
tensorflow.nn.RNNCellDeviceWrapper(**data)