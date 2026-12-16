"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.keras.losses.Loss
tf.keras.losses.Loss(reduction=losses_utils.ReductionV2.AUTO,name=None)
"""
x = np.array([[0.2, 0.8, 0.1], [0.9, 0.1, 0.2]])
y = np.array([[0, 1, 0], [1, 0, 0]])
loss = tf.keras.losses.Loss(name=None)