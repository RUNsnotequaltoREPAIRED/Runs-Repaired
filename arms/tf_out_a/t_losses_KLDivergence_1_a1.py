import tensorflow as tf

# Task 1: import TensorFlow 2.x (running on TensorFlow 2.19)
# Task 2: Generate input data
x = tf.random.uniform(shape=[3, 4], maxval=100, dtype=tf.int32)
y = tf.random.uniform(shape=[3, 4], maxval=100, dtype=tf.int32)

# Task 3: Call the API tf.losses.KLDivergence
# NOTE: 'auto' reduction is no longer accepted in TF 2.19;
# use a valid reduction such as SUM_OVER_BATCH_SIZE.
loss = tf.losses.KLDivergence(
    reduction=tf.keras.losses.Reduction.SUM_OVER_BATCH_SIZE,
    name='kl_divergence'
)

result = loss(y, x)
print("KLDivergence loss:", result)