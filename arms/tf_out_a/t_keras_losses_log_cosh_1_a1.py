'''
Task 1: import TensorFlow
Task 2: Generate input data
Task 3: Call the API tf.keras.losses.logcosh
tf.keras.losses.logcosh(y_true, y_pred)
'''

import tensorflow as tf


def log_cosh_loss(y_true, y_pred):
    '''
    Task 4: Implement log cosh loss
    '''
    return tf.keras.losses.logcosh(y_true, y_pred)


def main():
    '''
    Task 5: Generate input data
    '''
    y_true = tf.constant([[1.0, 0.0], [0.0, 1.0]])
    y_pred = tf.constant([[1.0, 0.0], [0.0, 1.0]])
    print('log_cosh_loss:', log_cosh_loss(y_true, y_pred).numpy())


if True:
    main()