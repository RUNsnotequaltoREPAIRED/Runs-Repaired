import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.nn.RNNCellResidualWrapper/93b0709a431e2fb17eae1f0dadeab5bd07d3782d.p', 'rb'))

def _is_rnn_cell(obj):
    return hasattr(obj, 'call') and hasattr(obj, 'output_size')

# Replace any non-RNNCell (e.g. pickled numpy array) with a valid RNNCell
if 'cell' in data and not _is_rnn_cell(data['cell']):
    units = int(np.asarray(data['cell']).size) or 1
    data['cell'] = tensorflow.compat.v1.nn.rnn_cell.BasicRNNCell(
        num_units=max(units, 1))

tensorflow.nn.RNNCellResidualWrapper(**data)