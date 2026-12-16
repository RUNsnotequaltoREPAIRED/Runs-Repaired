'''
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.experimental.numpy.isposinf
tf.experimental.numpy.isposinf(x)
'''
x = np.array([np.inf, -np.inf, np.PINF, -np.inf, np.PINF, np.inf, -np.inf, np.PINF])
y = tf.experimental.numpy.isposinf(x)