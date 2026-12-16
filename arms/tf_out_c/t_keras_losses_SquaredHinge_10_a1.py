"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.keras.losses.SquaredHinge
tf.keras.losses.SquaredHinge(reduction=losses_utils.ReductionV2.AUTO,name='squared_hinge')
"""
labels = tf.constant([1, 0, 0, 1])
predictions = tf.constant([0.75, 0.25, 0.25, 0.75])
loss = tf.keras.losses.SquaredHinge(name='squared_hinge')
loss = tf.keras.losses.SquaredHinge(reduction=tf.keras.losses.Reduction.SUM_OVER_BATCH_SIZE, name='squared_hinge')