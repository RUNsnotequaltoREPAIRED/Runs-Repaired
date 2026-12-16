import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.nn.RNNCellResidualWrapper/941cf2252fdeae45dfc45076b8de74c491ca175a.p', 'rb'))
cell = data.pop('cell', None)
if isinstance(cell, tuple) and len(cell) == 2:
    import tensorflow.python.keras.layers as layers
    cell = layers.LSTMCell(cell[1])
elif not hasattr(cell, 'call'):
    import tensorflow.python.keras.layers as layers
    cell = layers.LSTMCell(4)
tensorflow.nn.RNNCellResidualWrapper(cell=cell, **data)