"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.keras.losses.SparseCategoricalCrossentropy
tf.keras.losses.SparseCategoricalCrossentropy(from_logits=False,reduction=losses_utils.ReductionV2.AUTO,name='sparse_categorical_crossentropy')
"""
x_train = tf.random.normal([1000, 10])
y_train = tf.random.uniform([1000], maxval=10, dtype=tf.int64)
loss_fn = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=False, name='sparse_categorical_crossentropy')
loss = loss_fn(y_train, x_train)