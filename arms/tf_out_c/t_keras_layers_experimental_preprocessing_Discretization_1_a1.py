"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.keras.layers.experimental.preprocessing.Discretization
tf.keras.layers.experimental.preprocessing.Discretization(bin_boundaries=None,num_bins=None,epsilon=0.01,**kwargs)
"""
tf.__version__
input_data = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
discretization = tf.keras.layers.Discretization(num_bins=3)
output = discretization(input_data)