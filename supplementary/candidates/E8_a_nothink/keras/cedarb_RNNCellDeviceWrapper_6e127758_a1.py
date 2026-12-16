import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.nn.RNNCellDeviceWrapper/6e127758b0ecf0153071429fa8efd9f4445fb9a8.p', 'rb'))
data = {k: v for k, v in data.items() if k != 'cell'}
tensorflow.nn.RNNCellDeviceWrapper(cell=tensorflow.nn.RNNCellDropoutWrapper(cell=tensorflow.keras.layers.SimpleRNNCell(3), input_size=3, dropout=0.5), **data)