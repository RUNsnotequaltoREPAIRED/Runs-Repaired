import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.nn.RNNCellResidualWrapper/941cf2252fdeae45dfc45076b8de74c491ca175a.p', 'rb'))

if not isinstance(data, dict):
    data = {}

cell = data.get('cell')
if not hasattr(cell, 'call') or not callable(cell):
    cell = tensorflow.keras.layers.SimpleRNNCell(4)

residual_fn = data.get('residual_fn')
if not callable(residual_fn):
    residual_fn = None

residual_sigma = data.get('residual_sigma', 0.0)
if not isinstance(residual_sigma, (int, float)):
    residual_sigma = 0.0

kwargs = {
    'cell': cell,
    'residual_fn': residual_fn,
    'residual_sigma': residual_sigma,
}

tensorflow.nn.RNNCellResidualWrapper(**kwargs)