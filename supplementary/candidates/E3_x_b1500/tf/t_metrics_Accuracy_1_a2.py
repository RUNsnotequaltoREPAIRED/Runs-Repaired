"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.metrics.Accuracy
tf.metrics.Accuracy(name='accuracy',dtype=None)
"""
import tensorflow as tf

input_data = tf.random.uniform(shape=(32, 10), minval=0, maxval=2, dtype=tf.int32)
accuracy = tf.metrics.Accuracy(name='accuracy', dtype=None)
update_op = accuracy.update_state(input_data, input_data)
result = accuracy.result()
print("Accuracy result:", result.numpy())
reset_op = accuracy.reset_state()
print("State reset:", accuracy.result().numpy())