"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.keras.callbacks.experimental.BackupAndRestore
tf.keras.callbacks.experimental.BackupAndRestore(backup_dir)
"""
input_data = tf.random.uniform((100, 1))
output_data = input_data * 2 + 1
backup_dir = './backup_dir'
backup_callback = tf.keras.callbacks.BackupAndRestore(backup_dir)
model = tf.keras.Sequential([tf.keras.layers.Dense(1, input_shape=(1,))])
model.compile(optimizer=tf.keras.optimizers.SGD(learning_rate=0.001), loss='mse')