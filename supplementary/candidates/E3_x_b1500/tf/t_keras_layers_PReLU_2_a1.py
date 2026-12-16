import numpy as np
import tensorflow as tf

x_train = np.random.rand(100).astype(np.float32)
y_train = ((x_train * 0.1) + 0.3)
model = tf.keras.Sequential()
model.add(tf.keras.layers.Dense(units=1, input_dim=1))
model.add(tf.keras.layers.PReLU(alpha_initializer='zeros', alpha_regularizer=None, alpha_constraint=None, shared_axes=None))
model.compile(loss='mse', optimizer=tf.keras.optimizers.SGD(learning_rate=0.2))
model.fit(x_train, y_train, epochs=100)
y_predict = model.predict(x_train)