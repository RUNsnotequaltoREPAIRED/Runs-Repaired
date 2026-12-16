import tensorflow as tf

# Task 2: Generate input data
x_train = tf.random.normal([1000, 10])
y_train = tf.random.uniform([1000], maxval=10, dtype=tf.int64)

# Task 3: Call the API tf.keras.losses.SparseCategoricalCrossentropy
loss_fn = tf.keras.losses.SparseCategoricalCrossentropy(
    from_logits=False,
    reduction='sum_over_batch_size',
    name='sparse_categorical_crossentropy'
)

loss = loss_fn(y_train, x_train)
print("Loss:", loss.numpy())