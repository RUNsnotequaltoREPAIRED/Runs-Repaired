import numpy as np
import tensorflow as tf

x_data = np.random.rand(100).astype(np.float32)
y_data = ((x_data * 0.1) + 0.3)
model = tf.keras.Sequential([tf.keras.layers.Dense(units=1, input_shape=[1])])
model.compile(optimizer=tf.keras.optimizers.SGD(learning_rate=0.5), loss='mean_squared_error')
model.fit(x_data, y_data, batch_size=10, epochs=500, verbose=False)
estimator_model = tf.keras.estimator.model_to_estimator(keras_model=model)