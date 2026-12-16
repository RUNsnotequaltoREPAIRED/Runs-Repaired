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