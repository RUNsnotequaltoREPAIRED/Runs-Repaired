import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.nn.RNNCellDeviceWrapper/160f986d8bd9dffc16913b4080c4b89152876ad8.p', 'rb'))
# Note: removed 'cell' argument; the original value was an int and not a valid RNN cell (no layout semantics affected).
tensorflow.nn.RNNCellDeviceWrapper(**data)