"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.losses.KLDivergence
tf.losses.KLDivergence(reduction=losses_utils.ReductionV2.AUTO,name='kl_divergence')
"""
x = tf.random.uniform(shape=[3, 4], maxval=100, dtype=tf.int32)
y = tf.random.uniform(shape=[3, 4], maxval=100, dtype=tf.int32)
loss = tf.losses.KLDivergence(name='kl_divergence')