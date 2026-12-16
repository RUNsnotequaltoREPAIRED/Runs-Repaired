import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.nn.RNNCellResidualWrapper/7c569370bde936e68eb284830d306ecff8aac2c5.p', 'rb'))
if isinstance(data, dict):
    for k, v in data.items():
        if isinstance(v, np.ndarray):
            data[k] = tensorflow.nn.rnn_cell.LSTMCell(v.shape[-1] if v.ndim > 1 else int(v))
data = data if not isinstance(data, dict) else data
tensorflow.nn.RNNCellResidualWrapper(**data)