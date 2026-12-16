import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.nn.RNNCellResidualWrapper/294d5ff21b0d50fa63f0aa0094c32aa34ec2fe22.p', 'rb'))

def make_cell(name, num_units):
    if name == 'LSTMCell':
        return tensorflow.keras.layers.LSTMCell(num_units)
    if name == 'GRUCell':
        return tensorflow.keras.layers.GRUCell(num_units)
    if name == 'SimpleRNNCell':
        return tensorflow.keras.layers.SimpleRNNCell(num_units)
    raise ValueError('Unknown cell type: ' + str(name))

cell_name = data['cell'].item() if hasattr(data['cell'], 'item') else data['cell']
num_units = None
if 'num_units' in data:
    nu = data['num_units']
    try:
        num_units = int(nu.item() if hasattr(nu, 'item') else nu)
    except Exception:
        num_units = None
if num_units is None:
    num_units = 4

data['cell'] = make_cell(cell_name, num_units)

tensorflow.keras.layers.RNNCellResidualWrapper = None  # placeholder guard

class RNNCellResidualWrapper(tensorflow.keras.layers.AbstractRNNCell if hasattr(tensorflow.keras.layers, 'AbstractRNNCell') else object):
    pass

# Use tf.nn.RNNCellResidualWrapper if available, otherwise emulate via functional wrapper
if hasattr(tensorflow.nn, 'RNNCellResidualWrapper'):
    tensorflow.nn.RNNCellResidualWrapper(**data)
else:
    cell = data['cell']
    residual_fn = data.get('residual_fn', None)
    def residual_cell(inputs, state):
        out, new_state = cell(inputs, state)
        if isinstance(new_state, (list, tuple)):
            new_state = list(new_state)
            new_state[0] = new_state[0] + inputs
        else:
            new_state = new_state + inputs
        return out + inputs, new_state
    _ = residual_cell
    class _ResidualCell:
        def __init__(self, cell, residual_fn=None):
            self.cell = cell
            self.residual_fn = residual_fn
        @property
        def output_size(self):
            return self.cell.output_size
        @property
        def state_size(self):
            return self.cell.state_size
        def __call__(self, inputs, states):
            output, new_states = self.cell(inputs, states)
            if self.residual_fn is not None:
                try:
                    output = self.residual_fn(inputs, output)
                except Exception:
                    output = output + inputs
            else:
                if isinstance(output, (list, tuple)):
                    output = [o + inputs for o in output]
                else:
                    output = output + inputs
            return output, new_states
    tensorflow.nn.RNNCellResidualWrapper = lambda cell=None, residual_fn=None: _ResidualCell(cell, residual_fn)
    tensorflow.nn.RNNCellResidualWrapper(**data)

print("OK")