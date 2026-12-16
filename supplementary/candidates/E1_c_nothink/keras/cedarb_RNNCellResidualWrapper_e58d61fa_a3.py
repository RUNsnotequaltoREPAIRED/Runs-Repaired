import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.nn.RNNCellResidualWrapper/e58d61fa55f27984a193268b4bf3dd316397ee6e.p', 'rb'))
# 'cell' was a numpy.ndarray, not an RNNCell; removed as it lacked the required '.call' interface.
tensorflow.nn.RNNCellResidualWrapper(**data)