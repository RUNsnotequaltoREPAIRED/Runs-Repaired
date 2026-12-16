import numpy as np
import tensorflow as tf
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