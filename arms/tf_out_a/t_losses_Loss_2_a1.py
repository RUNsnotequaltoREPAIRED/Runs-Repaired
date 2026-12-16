'''
Task 1: import TensorFlow
Task 2: Generate input data
Task 3: Call the API tf.losses.Loss
tf.losses.Loss(reduction=losses_utils.ReductionV2.SUM_OVER_BATCH_SIZE,name=None)
'''
import numpy as np
import tensorflow as tf

x = np.random.rand(10, 1)
y = np.random.rand(10, 1)
loss = tf.losses.Loss(reduction=tf.losses.Reduction.SUM_OVER_BATCH_SIZE, name=None)