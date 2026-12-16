import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.nn.RNNCellResidualWrapper/941cf2252fdeae45dfc45076b8de74c491ca175a.p', 'rb'))

# Fix: replace invalid cell (complex number) with a valid RNN cell
if 'cell' in data and not hasattr(data['cell'], 'call'):
    data['cell'] = tensorflow.keras.layers.SimpleRNNCell(3)

tensorflow.nn.RNNCellResidualWrapper(**data)