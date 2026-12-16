import numpy as np
import tensorflow as tf

x = np.random.random((1, 10, 4))
cell = tf.keras.layers.SimpleRNNCell(units=32)
outputs = []
state = cell.get_initial_state(batch_size=1)
state = tf.cast(state, tf.float32)
for i in range(10):
    (output, state) = cell(x[:, i, :], state)
    outputs.append(output)
outputs = tf.stack(outputs)