import numpy as np
import tensorflow as tf

x = np.random.rand(32, 10, 8)
y = np.random.randint(10, size=(32, 10))
cell = tf.keras.layers.LSTMCell(10)
outputs = []
state = cell.get_initial_state(batch_size=32, dtype=tf.keras.backend.floatx()) if 'dtype' in tf.keras.layers.LSTMCell.get_initial_state.__code__.co_varnames else None
if state is None:
    state = [tf.zeros((32, 10)), tf.zeros((32, 10))]
for t in range(10):
    (output, state) = cell(x[:, t, :], state)
    outputs.append(output)
output = tf.stack(outputs, axis=1)
model = tf.keras.Sequential()
model.add(tf.keras.layers.Embedding(input_dim=1000, output_dim=64))
model.add(tf.keras.layers.LSTM(128))