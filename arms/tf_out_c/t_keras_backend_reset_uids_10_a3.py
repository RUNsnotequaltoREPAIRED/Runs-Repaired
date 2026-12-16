"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.keras.backend.clear_session
tf.keras.backend.clear_session()
"""
import tensorflow as tf

input_data = tf.random.uniform(shape=(10, 10))
tf.keras.backend.clear_session()