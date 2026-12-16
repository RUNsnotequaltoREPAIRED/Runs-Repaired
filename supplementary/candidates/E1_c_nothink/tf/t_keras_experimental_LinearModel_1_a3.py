"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.keras.experimental.LinearModel
tf.keras.experimental.LinearModel(units=1,activation=None,use_bias=True,kernel_initializer='zeros',bias_initializer='zeros',kernel_regularizer=None,bias_regularizer=None,**kwargs)
"""
import tensorflow as tf

X_train = tf.constant([[1.0], [2.0], [3.0], [4.0]])
y_train = tf.constant([[0.0], [0.0], [1.0], [1.0]])
model = tf.keras.experimental.LinearModel.__func__(units=1, activation=None, use_bias=True, kernel_initializer='zeros', bias_initializer='zeros', kernel_regularizer=None, bias_regularizer=None)
model.compile(optimizer='sgd', loss='mse')
model.fit(X_train, y_train, batch_size=4, epochs=100, verbose=0)