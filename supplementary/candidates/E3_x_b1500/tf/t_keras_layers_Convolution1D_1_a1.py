import tensorflow as tf

# Task 1: import TensorFlow 2.10.0
# Task 2: Generate input data
# Task 3: Call the API tf.keras.layers.Convolution1D
# tf.keras.layers.Convolution1D(filters, kernel_size, strides=1, padding='valid',
#     data_format='channels_last', dilation_rate=1, groups=1, activation=None,
#     use_bias=True, kernel_initializer='glorot_uniform', bias_initializer='zeros',
#     kernel_regularizer=None, bias_regularizer=None, activity_regularizer=None,
#     kernel_constraint=None, bias_constraint=None, **kwargs)

input_data = tf.random.uniform(shape=(1, 3, 3), minval=0, maxval=10)
conv_layer = tf.keras.layers.Convolution1D(filters=1, kernel_size=2, strides=1, padding='valid', activation='relu')
output = conv_layer(input_data)
print(output)