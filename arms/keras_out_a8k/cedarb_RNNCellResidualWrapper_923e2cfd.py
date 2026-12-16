import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.nn.RNNCellResidualWrapper/923e2cfd985926a2592882e2c928be1d65625850.p', 'rb'))

# The pickled 'cell' argument is a numpy.ndarray, which is not a valid RNN cell.
# Replace it with a real Keras RNN cell sized from the array before constructing the wrapper.
cell = data.pop('cell', None)
if not callable(getattr(cell, 'call', None)):
    if isinstance(cell, np.ndarray) and cell.ndim > 0:
        units = int(cell.shape[-1])
    else:
        units = 1
    cell = tensorflow.keras.layers.SimpleRNNCell(units)

tensorflow.nn.RNNCellResidualWrapper(cell, **data)