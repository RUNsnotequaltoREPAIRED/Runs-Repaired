import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.nn.RNNCellResidualWrapper/923e2cfd985926a2592882e2c928be1d65625850.p', 'rb'))
if 'cell' in data and not hasattr(data['cell'], 'call'):
    num_units = int(np.prod(data['cell'].shape)) if isinstance(data['cell'], np.ndarray) and data['cell'].ndim > 0 else 1
    data['cell'] = tensorflow.nn.rnn_cell.LSTMCell(max(num_units, 1))
tensorflow.nn.RNNCellResidualWrapper(**data)