import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.nn.RNNCellDeviceWrapper/d66a266039585a429a60ebd0df275df78ff76dbc.p', 'rb'))
# cell was a numpy.ndarray, not a valid RNN cell; removed so wrapper gets no cell argument
tensorflow.nn.RNNCellDeviceWrapper(**data)