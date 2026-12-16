import pickle
import numpy as np
import tensorflow

class Cell(tensorflow.nn.rnn_cell.RNNCell):
    def __init__(self, units, **kwargs):
        super().__init__(**kwargs)
        self._units = units

    @property
    def state_size(self):
        return self._units

    @property
    def output_size(self):
        return self._units

    def build(self, input_shape):
        self.kernel = self.add_weight("kernel", [input_shape[-1], self._units])
        self.built = True

    def call(self, inputs, state):
        output = tensorflow.matmul(inputs, self.kernel)
        return output, state


data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.nn.RNNCellResidualWrapper/7e3226366044f849f9280673dfd9262391227a79.p', 'rb'))
data['cell'] = Cell(8)
tensorflow.nn.RNNCellResidualWrapper(**data)