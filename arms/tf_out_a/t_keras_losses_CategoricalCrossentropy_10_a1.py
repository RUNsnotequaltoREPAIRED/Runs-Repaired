import tensorflow as tf

# Task 2: Generate input data
input_data = tf.random.uniform([3, 5], seed=1)
target_data = tf.constant([[0, 0, 1, 0, 0], [0, 1, 0, 0, 0], [0, 0, 0, 1, 0]])

# Task 3: Call the API tf.keras.losses.CategoricalCrossentropy
loss_fn = tf.keras.losses.CategoricalCrossentropy(
    from_logits=False,
    label_smoothing=0.0,
    axis=-1,
    reduction=tf.keras.losses.Reduction.SUM_OVER_BATCH_SIZE,
    name='categorical_crossentropy'
)
loss = loss_fn(target_data, input_data)
print(loss)