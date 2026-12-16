import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.nn.RNNCellResidualWrapper/d6df3ccee40cadaef9e6593c5b6268dcfc129700.p', 'rb'))

if not isinstance(data, dict):
    data = {'cell': data}

cell = data.get('cell')
if not callable(getattr(cell, 'call', None)):
    units = int(cell) if isinstance(cell, (int, float, np.integer, np.floating)) else 8
    cell = tensorflow.keras.layers.SimpleRNNCell(units)
data['cell'] = cell

residual_fn = data.get('residual_fn')
if residual_fn is not None and not callable(residual_fn):
    del data['residual_fn']

tensorflow.nn.RNNCellResidualWrapper(**data)