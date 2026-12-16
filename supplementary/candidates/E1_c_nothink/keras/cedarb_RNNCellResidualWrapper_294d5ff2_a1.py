import pickle
import numpy
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.nn.RNNCellResidualWrapper/294d5ff21b0d50fa63f0aa0094c32aa34ec2fe22.p', 'rb'))
data = {k: v for k, v in data.items() if k != 'cell'}
tensorflow.nn.RNNCellResidualWrapper(**data)