import tensorflow as tf

x_train = [1, 2, 3, 4, 5]
y_train = [1, 2, 3, 4, 5]
x_test = [5, 4, 3, 2, 1]
y_test = [5, 4, 3, 2, 1]
inner_optimizer = tf.keras.optimizers.SGD(learning_rate=0.01)
optimizer = tf.keras.mixed_precision.LossScaleOptimizer(inner_optimizer, dynamic=True, initial_scale=None, dynamic_growth_steps=None)