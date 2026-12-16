import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.nn.RNNCellResidualWrapper/771cc5e46b6530e79896176077183a9710279b6c.p', 'rb'))
if 'cell' in data and isinstance(data['cell'], np.ndarray):
    data['cell'] = tensorflow.nn.RNNCellDropoutWrapper(tensorflow.keras.layers.SimpleRNNCell(data['cell'].shape[-1]))
tensorflow.nn.RNNCellResidualWrapper(**data)