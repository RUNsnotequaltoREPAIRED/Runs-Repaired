"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.losses.Huber
tf.losses.Huber(delta=1.0,reduction=losses_utils.ReductionV2.AUTO,name='huber_loss')
"""
x = np.array([[1.0], [2.0], [3.0], [4.0], [5.0]])
y = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
loss_fn = tf.losses.Huber(delta=1.0, name='huber_loss')
loss = loss_fn(y, x)