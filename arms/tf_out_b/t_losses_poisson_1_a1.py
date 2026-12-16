"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.losses.Poisson
tf.losses.Poisson(reduction=losses_utils.ReductionV2.AUTO,name='poisson')
"""
y_true = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
y_pred = np.array([[0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8]])
poisson = tf.losses.Poisson(name='poisson')