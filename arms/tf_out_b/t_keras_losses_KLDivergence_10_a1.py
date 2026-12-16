"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.keras.losses.KLDivergence
tf.keras.losses.KLDivergence(reduction=losses_utils.ReductionV2.AUTO,name='kl_divergence')
"""
y_true = tf.constant([[0.0, 1.0], [0.0, 0.0]])
y_pred = tf.constant([[1.0, 1.0], [1.0, 1.0]])
kl_divergence = tf.keras.losses.KLDivergence(name='kl_divergence')