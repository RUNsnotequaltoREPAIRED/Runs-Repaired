Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.optimizers.get
tf.optimizers.get(identifier)
"""
import tensorflow as tf

x = tf.constant([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
y = tf.constant([[10.0], [20.0]])
optimizer = tf.optimizers.get('SGD')
optimizer.lr = 0.1

def loss_function(x, y):
    return tf.reduce_mean(tf.square((x - y)))
with tf.GradientTape() as tape:
    pred = tf.matmul(x, [[0.1], [0.2], [0.3]])
    loss = loss_function(pred, y)