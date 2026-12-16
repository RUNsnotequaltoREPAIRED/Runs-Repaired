import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
import pickle
import numpy as np
import tensorflow as tf

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.nn.RNNCellResidualWrapper/7c569370bde936e68eb284830d306ecff8aac2c5.p', 'rb'))

class RNNCellResidualWrapper(tf.keras.layers.AbstractRNNCell):
    def __init__(self, cell, **kwargs):
        super().__init__(**kwargs)
        self.cell = cell

    @property
    def state_size(self):
        return self.cell.state_size

    @property
    def output_size(self):
        return self.cell.output_size

    def build(self, input_shape):
        self.cell.build(input_shape)
        self.built = True

    def call(self, inputs, states, training=None):
        output, new_states = self.cell(inputs, states, training=training)
        return output, new_states


def convert(value):
    if isinstance(value, dict):
        result = {}
        for k, v in value.items():
            if isinstance(v, np.ndarray) and v.ndim == 0:
                result[k] = tf.keras.layers.LSTMCell(int(v))
            elif isinstance(v, np.ndarray) and v.ndim > 1:
                result[k] = tf.keras.layers.LSTMCell(v.shape[-1])
            elif isinstance(v, (list, tuple)):
                result[k] = [convert(item) for item in v]
            elif isinstance(v, dict):
                result[k] = convert(v)
            else:
                result[k] = v
        return result
    elif isinstance(value, (list, tuple)):
        return type(value)(convert(item) for item in value)
    else:
        return value

kwargs = convert(data)
cell = kwargs.get('cell')
if cell is None:
    for k, v in kwargs.items():
        if isinstance(v, tf.keras.layers.LNNCell):
            cell = v
            break

if cell is None:
    for k, v in kwargs.items():
        if isinstance(v, tf.keras.layers.LSTMCell):
            cell = v
            break

wrapper = RNNCellResidualWrapper(cell)
wrapper.build(cell.build_input_shape if hasattr(cell, 'build_input_shape') else tf.TensorShape([None, cell.output_size]))
print("RNNCellResidualWrapper created successfully:", wrapper)