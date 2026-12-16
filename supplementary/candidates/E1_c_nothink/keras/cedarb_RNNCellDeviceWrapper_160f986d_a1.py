import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.nn.RNNCellDeviceWrapper/160f986d8bd9dffc16913b4080c4b89152876ad8.p', 'rb'))
# Note: an argument providing the wrapped cell (an int, not a valid cell) was removed; no time-major layout change applies here.
del data['cell']
tensorflow.nn.RNNCellDeviceWrapper(**data)