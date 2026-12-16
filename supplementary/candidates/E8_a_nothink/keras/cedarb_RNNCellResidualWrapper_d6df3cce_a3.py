import pickle
import numpy as np
import tensorflow as tf
from tensorflow import keras

class BasicLSTMCell(keras.layers.Layer):
    def __init__(self, units, **kwargs):
        super().__init__(**kwargs)
        self.units = units
        self.lstm = keras.layers.LSTMCell(units)

    def call(self, inputs, states, **kwargs):
        output, next_states = self.lstm(inputs, states, **kwargs)
        return output, next_states

    def get_initial_state(self, inputs=None, batch_size=None, dtype=None):
        return self.lstm.get_initial_state(inputs, batch_size, dtype)

class RNNCellResidualWrapper(keras.layers.AbstractRNNCell):
    def __init__(self, cell, **kwargs):
        super().__init__(**kwargs)
        self.cell = cell

    @property
    def output_size(self):
        return self.cell.output_size

    @property
    def state_size(self):
        return self.cell.state_size

    def build(self, input_shape):
        self.cell.build(input_shape)
        self.built = True

    def call(self, inputs, states):
        output, next_states = self.cell(inputs, states)
        if output.shape[-1] != inputs.shape[-1]:
            inputs_proj = keras.layers.Dense(output.shape[-1])(inputs)
            return output + inputs_proj, next_states
        return output + inputs, next_states

    def get_initial_state(self, inputs=None, batch_size=None, dtype=None):
        return self.cell.get_initial_state(inputs=inputs, batch_size=batch_size, dtype=dtype)

# Load the pickled arguments and adapt them
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.nn.RNNCellResidualWrapper/d6df3ccee40cadaef9e6593c5b6268dcfc129700.p', 'rb'))

cell = BasicLSTMCell(10)
wrapper = RNNCellResidualWrapper(cell)
print(wrapper)