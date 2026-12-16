import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.nn.RNNCellResidualWrapper/93b0709a431e2fb17eae1f0dadeab5bd07d3782d.p', 'rb'))

cell = data.get('cell')
if not hasattr(cell, 'call'):
    if isinstance(cell, np.ndarray) and cell.ndim > 0:
        units = int(cell.shape[-1])
    else:
        units = 10
    data['cell'] = tensorflow.keras.layers.LSTMCell(units)

tensorflow.nn.RNNCellResidualWrapper(**data)