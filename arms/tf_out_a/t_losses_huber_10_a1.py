import numpy as np
import tensorflow as tf

# Task 1: import TensorFlow
# Task 2: Generate input data
x = np.array([[1.0], [2.0], [3.0], [4.0], [5.0]])
y = np.array([1.0, 2.0, 3.0, 4.0, 5.0])

# Task 3: Call the API tf.losses.Huber
loss_fn = tf.losses.Huber(delta=1.0, reduction=tf.losses.Reduction.SUM_OVER_BATCH_SIZE, name='huber_loss')
loss = loss_fn(y, x)
print(loss)