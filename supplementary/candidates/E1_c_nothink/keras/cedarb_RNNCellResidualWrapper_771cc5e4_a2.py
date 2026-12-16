import pickle
import numpy
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.nn.RNNCellResidualWrapper/771cc5e46b6530e79896176077183a9710279b6c.p', 'rb'))
# Note: the removed 'cell' argument previously supplied a numpy.ndarray, which cannot act as an RNN cell wrapper input.
tensorflow.nn.RNNCellResidualWrapper(**{k: v for k, v in data.items() if k != 'cell'})