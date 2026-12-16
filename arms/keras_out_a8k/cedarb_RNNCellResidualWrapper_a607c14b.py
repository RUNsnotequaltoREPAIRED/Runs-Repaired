import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.nn.RNNCellResidualWrapper/a607c14bc1dc1eca2920d612a52ed58ec6914a77.p', 'rb'))

cell = data.get('cell')
if not hasattr(cell, 'call'):
    units = 1
    if isinstance(cell, np.ndarray) and cell.size > 0 and np.issubdtype(cell.dtype, np.number):
        try:
            units = max(int(np.abs(cell).max()), 1)
        except Exception:
            units = 1
    data['cell'] = tensorflow.keras.layers.SimpleRNNCell(units=units)

tensorflow.nn.RNNCellResidualWrapper(**data)