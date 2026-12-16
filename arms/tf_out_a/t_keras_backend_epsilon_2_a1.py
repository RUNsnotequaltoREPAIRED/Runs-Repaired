'''
Task 1: import TensorFlow
Task 2: Generate input data
Task 3: Call the API tf.keras.backend.epsilon
tf.keras.backend.epsilon()
'''
import tensorflow as tf

x = tf.constant([[1, 2, 3], [4, 5, 6]], dtype=tf.float32)
y = tf.constant([[7, 8, 9], [10, 11, 12]], dtype=tf.float32)
tf.keras.backend.epsilon()
tf.keras.backend.is_keras_tensor(x)
tf.keras.backend.is_sparse(x)
if hasattr(tf.keras.backend, 'learning_phase'):
    tf.keras.backend.learning_phase()