# Task 1: import TensorFlow (2.19)
import tensorflow as tf

# Task 2: Generate input data
input_data = tf.random.uniform((100, 1))
output_data = ((input_data * 2) + 1)
backup_dir = './backup_dir'

# Task 3: Call the API tf.keras.callbacks.BackupAndRestore
# (moved out of `experimental` in TF >= 2.11 / Keras 3)
backup_callback = tf.keras.callbacks.BackupAndRestore(backup_dir)

model = tf.keras.Sequential([tf.keras.Input(shape=(1,)), tf.keras.layers.Dense(1)])
model.compile(optimizer=tf.keras.optimizers.SGD(learning_rate=0.001), loss='mse')
model.fit(input_data, output_data, epochs=1, callbacks=[backup_callback], verbose=0)