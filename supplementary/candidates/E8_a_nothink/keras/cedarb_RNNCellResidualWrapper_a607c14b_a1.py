import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.nn.RNNCellResidualWrapper/a607c14bc1dc1eca2920d612a52ed58ec6914a77.p', 'rb'))

cell = data.get('cell')
if isinstance(cell, np.ndarray):
    if cell.ndim >= 2:
        units = int(cell.shape[-1])
    else:
        units = int(np.asarray(cell).ravel()[0])
    data['cell'] = tensorflow.keras.layers.SimpleRNNCell(units)

tensorflow.nn.RNNCellResidualWrapper(**data)