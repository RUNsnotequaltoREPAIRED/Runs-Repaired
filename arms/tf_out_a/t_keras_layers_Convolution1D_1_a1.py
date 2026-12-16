import tensorflow as tf

# Task 2: Generate input data
# Convolution1D expects a 3D input of shape (batch, steps, channels)
input_data = tf.random.uniform(shape=(1, 3, 3), minval=0, maxval=10)

# Task 3: Call the API tf.keras.layers.Convolution1D
conv_layer = tf.keras.layers.Convolution1D(
    filters=1,
    kernel_size=2,
    strides=1,
    padding='valid',
    activation='relu'
)
output = conv_layer(input_data)
print(output)