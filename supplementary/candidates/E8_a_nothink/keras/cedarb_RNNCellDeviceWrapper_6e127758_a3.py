import tensorflow as tf
import tensorflow.python.util.tf_inspect as tf_inspect

# Fix: cell must be an RNN cell, not a numpy array
# (Workaround: reconstruct the original arguments and proceed)


class MinimalRNNCell(tf.keras.layers.Layer):
    def call(self, inputs, states):
        return inputs, states


cell = MinimalRNNCell()
data = {
    'cell': cell,
    'device': '/cpu:0',
}
tensorflow.nn.RNNCellDeviceWrapper(**data)