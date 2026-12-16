import tensorflow as tf
import numpy as np

x = np.random.rand(32, 10, 8)
y = np.random.randint(10, size=(32, 10))
cell = tf.keras.layers.LSTMCell(10)
outputs = []
inputs = tf.convert_to_tensor(x[:, 0, :], dtype=tf.float32)
state = cell.get_initial_state(batch_size=32, dtype=tf.float32)
state = [state, state] if not isinstance(state, list) else state
for t in range(10):
    (output, state) = cell(x[:, t, :], state)
    outputs.append(output)
output = tf.stack(outputs, axis=1)
model = tf.keras.Sequential()
model.add(tf.keras.layers.Embedding(input_dim=1000, output_dim=64))
model.add(tf.keras.layers.LSTM(128))