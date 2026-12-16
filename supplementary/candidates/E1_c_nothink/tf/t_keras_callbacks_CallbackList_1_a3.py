'''
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.keras.callbacks.CallbackList
tf.keras.callbacks.CallbackList(callbacks=None,add_history=False,add_progbar=False,model=None,**params)
'''

import tensorflow as tf


def main():
    print(tf.__version__)
    input_data = tf.keras.Input(shape=(2,))
    output_data = tf.keras.layers.Dense(1)(input_data)
    model = tf.keras.Model(inputs=input_data, outputs=output_data)
    model.compile(optimizer='adam', loss='mse')
    callbacks = tf.keras.callbacks.CallbackList(callbacks=[tf.keras.callbacks.EarlyStopping(monitor='loss', patience=1)])
    model.fit(x=tf.constant([[1, 1]], dtype=tf.float32), y=tf.constant([[1]], dtype=tf.float32), batch_size=1, epochs=10, callbacks=callbacks)

if True:
    main()