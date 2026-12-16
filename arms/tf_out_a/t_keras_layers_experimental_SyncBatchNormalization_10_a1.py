"""
Task 1: import TensorFlow
Task 2: Generate input data
Task 3: Call the API tf.keras.layers.SyncBatchNormalization
tf.keras.layers.SyncBatchNormalization(axis=-1,momentum=0.99,epsilon=0.001,center=True,scale=True,beta_initializer='zeros',gamma_initializer='ones',moving_mean_initializer='zeros',moving_variance_initializer='ones',beta_regularizer=None,gamma_regularizer=None,beta_constraint=None,gamma_constraint=None,**kwargs)
"""
import tensorflow as tf

x_data = tf.random.normal([4, 32, 32, 3])
model = tf.keras.layers.SyncBatchNormalization(axis=(- 1), momentum=0.99, epsilon=0.001, center=True, scale=True, beta_initializer='zeros', gamma_initializer='ones', moving_mean_initializer='zeros', moving_variance_initializer='ones', beta_regularizer=None, gamma_regularizer=None, beta_constraint=None, gamma_constraint=None)
model.build(x_data.shape)