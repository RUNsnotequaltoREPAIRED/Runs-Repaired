import tensorflow as tf

# Task 1: import TensorFlow (2.19)
# Task 2: Generate input data
X_train = tf.constant([[1.0], [2.0], [3.0], [4.0]])
y_train = tf.constant([[0.0], [0.0], [1.0], [1.0]])

# Task 3: tf.keras.experimental.LinearModel was removed in newer Keras versions.
# Equivalent functionality is provided by a single Dense layer inside a Sequential model.
model = tf.keras.Sequential([
    tf.keras.layers.Dense(
        units=1,
        activation=None,
        use_bias=True,
        kernel_initializer='zeros',
        bias_initializer='zeros',
        kernel_regularizer=None,
        bias_regularizer=None
    )
])
model.compile(optimizer='sgd', loss='mse')
model.fit(X_train, y_train, batch_size=4, epochs=100, verbose=0)