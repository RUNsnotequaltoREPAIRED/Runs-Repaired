import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.nn.RNNCellDeviceWrapper/6573b7fac3e484498111881ac9404954ed0ad3ea.p', 'rb'))
data.pop('cell', None)
tensorflow.nn.RNNCellDeviceWrapper(**data)
# NOTE: the 'cell' argument was removed; the positional cell (inputs array) must be supplied as an RNNCell instance, not a raw ndarray, so no time-major layout semantics apply here.