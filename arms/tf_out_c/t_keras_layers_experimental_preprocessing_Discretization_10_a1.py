"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.keras.layers.experimental.preprocessing.Discretization
tf.keras.layers.experimental.preprocessing.Discretization(bin_boundaries=None,num_bins=None,epsilon=0.01,**kwargs)
"""
num_samples = 100
num_features = 1
num_bins = 4
data = np.random.rand(num_samples, num_features)
discretization_layer = tf.keras.layers.Discretization(num_bins=num_bins)
discretized_data = discretization_layer(data)
discretization_layer = tf.keras.layers.Discretization(num_bins=num_bins)
model = tf.keras.Sequential([tf.keras.layers.Input(shape=(num_features,)), discretization_layer])