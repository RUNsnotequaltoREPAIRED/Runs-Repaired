"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.keras.callbacks.experimental.BackupAndRestore
tf.keras.callbacks.experimental.BackupAndRestore(backup_dir)
"""
x = tf.random.normal([4, 10])
y = tf.range(4)
dataset = tf.data.Dataset.from_tensor_slices((x, y))
dataset = dataset.repeat(100)
dataset = dataset.batch(32)
backup_dir = './backup'
backup_and_restore_callback = tf.keras.callbacks.BackupAndRestore(backup_dir)
model = tf.keras.Sequential([tf.keras.layers.Dense(10, activation='relu'), tf.keras.layers.Dense(1)])
model.compile(optimizer=tf.keras.optimizers.SGD(0.001), loss=tf.keras.losses.MeanSquaredError())