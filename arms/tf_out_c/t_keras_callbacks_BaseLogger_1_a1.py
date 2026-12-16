"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.keras.callbacks.BaseLogger
tf.keras.callbacks.BaseLogger(stateful_metrics=None)
"""
x_train = np.random.random((1000, 32))
y_train = np.random.random((1000, 10))
x_val = np.random.random((200, 32))
y_val = np.random.random((200, 10))
x_test = np.random.random((200, 32))
y_test = np.random.random((200, 10))
logger = tf.keras.callbacks.CSVLogger()
model = tf.keras.Sequential()
model.add(tf.keras.layers.Dense(32, activation='relu', input_dim=32))
model.add(tf.keras.layers.Dense(10, activation='softmax'))