import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.nn.RNNCellDeviceWrapper/6573b7fac3e484498111881ac9404954ed0ad3ea.p', 'rb'))
# Removing argument 'cell' (a numpy.ndarray, not an RNNCell): no time_major/layout semantics involved for downstream users.
del data['cell']
tensorflow.nn.RNNCellDeviceWrapper(**data)