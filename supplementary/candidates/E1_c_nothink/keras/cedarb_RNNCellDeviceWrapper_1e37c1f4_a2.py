import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.nn.RNNCellDeviceWrapper/1e37c1f4e61785622033d71a9c0c0c2b0ffd0a56.p', 'rb'))
# Removed argument 'cell' (a numpy.ndarray, not an RNNCell); time-major/other layout semantics unchanged.
data.pop('cell', None)
tensorflow.nn.RNNCellDeviceWrapper(**data)