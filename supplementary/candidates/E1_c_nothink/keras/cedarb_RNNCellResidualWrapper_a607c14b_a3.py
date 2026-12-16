import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.nn.RNNCellResidualWrapper/a607c14bc1dc1eca2920d612a52ed58ec6914a77.p', 'rb'))
# 'cell' argument must be an RNN cell object, not a numpy array; removed cell to avoid AttributeError
data.pop('cell', None)
tensorflow.nn.RNNCellResidualWrapper(**data)