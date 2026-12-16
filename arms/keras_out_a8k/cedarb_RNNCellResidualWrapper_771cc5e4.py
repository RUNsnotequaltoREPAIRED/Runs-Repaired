import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.nn.RNNCellResidualWrapper/771cc5e46b6530e79896176077183a9710279b6c.p', 'rb'))

cell = data.get('cell')
if not (hasattr(cell, 'call') and callable(getattr(cell, 'call'))):
    data['cell'] = tensorflow.keras.layers.SimpleRNNCell(10)

residual_fn = data.get('residual_fn')
if residual_fn is not None and not callable(residual_fn):
    del data['residual_fn']

tensorflow.nn.RNNCellResidualWrapper(**data)