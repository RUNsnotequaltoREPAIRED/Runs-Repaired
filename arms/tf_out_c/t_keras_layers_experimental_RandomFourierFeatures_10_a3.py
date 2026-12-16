import tensorflow as tf
import numpy as np

"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.keras.layers.experimental.RandomFourierFeatures
tf.keras.layers.experimental.RandomFourierFeatures(output_dim,kernel_initializer='gaussian',scale=None,trainable=False,name=None,**kwargs)
"""
input_dim = 2
num_train_examples = 1000
num_test_examples = 100
train_input = np.random.random((num_train_examples, input_dim))
test_input = np.random.random((num_test_examples, input_dim))
output_dim = 5
scale = 1.0
rff_layer = tf.keras.layers.RandomFourierFeatures(output_dim, scale=scale)
train_features = rff_layer(train_input)
test_features = rff_layer(test_input)
assert (train_features.shape == (num_train_examples, output_dim))
assert (test_features.shape == (num_test_examples, output_dim))