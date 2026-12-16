import tensorflow as tf

# Task 1: import TensorFlow
# Task 2: Generate input data
# Task 3: Call the API tf.metrics.Accuracy
# tf.metrics.Accuracy(name='accuracy', dtype=None)

input_data = tf.random.uniform(shape=(32, 10), minval=0, maxval=2, dtype=tf.int32)
accuracy = tf.metrics.Accuracy()
update_op = accuracy.update_state(input_data, input_data)
result = accuracy.result()
reset_op = accuracy.reset_state()