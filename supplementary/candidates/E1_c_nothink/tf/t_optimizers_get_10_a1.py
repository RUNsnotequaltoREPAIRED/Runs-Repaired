import tensorflow as tf

x_train = [1.0, 2.0, 3.0, 4.0]
y_train = [0.0, (- 1.0), (- 2.0), (- 3.0)]
optimizer = tf.optimizers.get(identifier='SGD')
model = tf.keras.Sequential([tf.keras.layers.Dense(units=1, input_shape=[1])])
model.compile(loss='mse', optimizer=optimizer)
model.fit(tf.constant(x_train, dtype=tf.float32), tf.constant(y_train, dtype=tf.float32), epochs=500)
model.predict(tf.constant([5.0], dtype=tf.float32))