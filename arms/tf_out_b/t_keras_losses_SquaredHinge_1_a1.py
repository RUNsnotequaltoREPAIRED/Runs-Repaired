"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.keras.losses.SquaredHinge
tf.keras.losses.SquaredHinge(reduction=losses_utils.ReductionV2.AUTO,name='squared_hinge')
"""
y_true = np.array([1, 0, 1, 1])
y_pred = np.array([0.9, 0.1, 0.2, 0.8])
loss_object = tf.keras.losses.SquaredHinge(name='squared_hinge')