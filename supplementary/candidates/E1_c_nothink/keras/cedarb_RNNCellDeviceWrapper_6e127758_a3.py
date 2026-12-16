import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.nn.RNNCellDeviceWrapper/6e127758b0ecf0153071429fa8efd9f4445fb9a8.p', 'rb'))
# Note: removing 'cell' (numpy.ndarray) since RNNCellDeviceWrapper requires an actual RNN cell object, not an array; downstream users must supply a valid cell to preserve execution layout.
del data['cell']
tensorflow.nn.RNNCellDeviceWrapper(**data)