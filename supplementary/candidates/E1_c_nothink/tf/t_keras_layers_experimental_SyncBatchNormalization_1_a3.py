import tensorflow as tf
print(tf.__version__)
try:
    tf.__version__
except:
    print('TensorFlow 2.10.0 is not installed')
input_data = tf.random.normal([10, 1, 1, 10])
bn = tf.keras.layers.SyncBatchNormalization(axis=(- 1), momentum=0.99, epsilon=0.001, center=True, scale=True, beta_initializer='zeros', gamma_initializer='ones', moving_mean_initializer='zeros', moving_variance_initializer='ones', beta_regularizer=None, gamma_regularizer=None, beta_constraint=None, gamma_constraint=None)
output_data = bn(input_data)