import numpy as np
import tensorflow as tf

x_train = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
y_train = np.array([[10.0], [20.0]])
opt = tf.keras.optimizers.Optimizer(name='sgd', learning_rate=0.01)
opt.iterations.assign(10)