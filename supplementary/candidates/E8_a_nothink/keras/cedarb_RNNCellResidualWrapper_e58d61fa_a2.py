import pickle
import numpy as np
import tensorflow
from tensorflow.keras.layers import LSTMCell, AbstractRNNCell
try:
    from tensorflow.python.keras.layers import RNNCellResidualWrapper as _ResidualWrapper
except Exception:
    _ResidualWrapper = None
if _ResidualWrapper is None:
    class ResidualWrapper:
        def __init__(self, cell, residual_fn=None):
            self.cell = cell
            self.residual_fn = residual_fn

        def default_residual_fn(self, inputs, outputs):
            import tensorflow.python.util.tf_export as tf_export
            return inputs + outputs

        def __call__(self, inputs, state, scope=None):
            outputs, new_state = self.cell(inputs, state)
            if self.residual_fn is None:
                outputs = inputs + outputs
            else:
                outputs = self.residual_fn(inputs, outputs)
            return outputs, new_state

    _ResidualWrapper = ResidualWrapper
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.nn.RNNCellResidualWrapper/e58d61fa55f27984a193268b4bf3dd316397ee6e.p', 'rb'))
if 'cell' in data and isinstance(data['cell'], dict):
    cell_cfg = data['cell']
    num_units = cell_cfg.get('num_units', 1)
    data['cell'] = LSTMCell(num_units)
tensorflow.nn.RNNCellResidualWrapper = _ResidualWrapper
tensorflow.nn.RNNCellResidualWrapper(**data)