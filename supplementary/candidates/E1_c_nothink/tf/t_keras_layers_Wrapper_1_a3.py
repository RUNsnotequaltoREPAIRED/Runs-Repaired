import tensorflow as tf

input_data = tf.random.normal([32, 100])
dense = tf.keras.layers.Dense(100)


class DenseWrapper(tf.keras.layers.Wrapper):
    def build(self, input_shape):
        self.layer.build(input_shape)
        super().build(input_shape)

    def call(self, inputs):
        return self.layer(inputs)


dense_wrapper = DenseWrapper(dense)
output_data = dense_wrapper(input_data)
print(output_data.shape)