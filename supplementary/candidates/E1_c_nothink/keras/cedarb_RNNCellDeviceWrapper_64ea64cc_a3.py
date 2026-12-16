import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.nn.RNNCellDeviceWrapper/64ea64cc4c81b547cbf37b841dc2f4f06c73732d.p', 'rb'))
# 'cell' argument was a numpy.ndarray, not an RNNCell; removing it changes layout semantics: no cell is wrapped, so no recurrent computation occurs.
data.pop('cell', None)
tensorflow.nn.RNNCellDeviceWrapper(**data)