import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.nn.RNNCellResidualWrapper/7c569370bde936e68eb284830d306ecff8aac2c5.p', 'rb'))

if 'cell' in data and isinstance(data['cell'], np.ndarray):
    units = int(data['cell'].shape[-1])
    data['cell'] = tensorflow.keras.layers.SimpleRNNCell(units)

tensorflow.nn.RNNCellResidualWrapper(**data)