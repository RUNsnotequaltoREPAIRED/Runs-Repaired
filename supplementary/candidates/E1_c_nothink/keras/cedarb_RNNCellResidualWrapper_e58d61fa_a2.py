import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.nn.RNNCellResidualWrapper/e58d61fa55f27984a193268b4bf3dd316397ee6e.p', 'rb'))
# The 'cell' argument was removed: it contained a numpy.ndarray instead of an RNN cell; downstream users must supply a valid tf.nn.RNNCell (layout unchanged, no time_major involved).
tensorflow.nn.RNNCellResidualWrapper(**{k: v for k, v in data.items() if k != 'cell'})