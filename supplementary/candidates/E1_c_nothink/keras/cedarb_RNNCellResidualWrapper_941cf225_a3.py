import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.nn.RNNCellResidualWrapper/941cf2252fdeae45dfc45076b8de74c491ca175a.p', 'rb'))
# 'cell' argument was a complex object, not a valid RNNCell; removing it changes no runtime layout semantics
data.pop('cell', None)
tensorflow.nn.RNNCellResidualWrapper(**data)