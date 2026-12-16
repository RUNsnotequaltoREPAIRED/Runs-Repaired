"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.losses.Loss
tf.losses.Loss(reduction=losses_utils.ReductionV2.AUTO,name=None)
"""
x = np.random.rand(10, 1)
y = np.random.rand(10, 1)
loss = tf.losses.Loss()