"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.keras.layers.experimental.preprocessing.Rescaling
tf.keras.layers.experimental.preprocessing.Rescaling(scale,offset=0.0,**kwargs)
"""
inputs = tf.range(10)
outputs = tf.keras.layers.Rescaling(2.0, -1.0)(inputs)
for i in range(10):
    print('{} --> {}'.format(inputs[i], outputs[i]))