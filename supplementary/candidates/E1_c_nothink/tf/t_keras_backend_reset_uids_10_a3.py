# Task 1: import TensorFlow 2.10.0
import tensorflow as tf

# Task 2: Generate input data
input_data = tf.random.uniform(shape=(10, 10))

# Task 3: Call the API tf.keras.backend.reset_uids
tf.keras.backend.clear_session()