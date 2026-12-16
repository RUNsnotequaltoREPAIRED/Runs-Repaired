"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.keras.layers.experimental.preprocessing.RandomCrop
tf.keras.layers.experimental.preprocessing.RandomCrop(height,width,seed=None,**kwargs)
"""
x = np.random.randint(0, 256, size=(1, 224, 224, 3))
x = tf.constant(x, dtype=tf.float32)
random_crop = tf.keras.layers.RandomCrop(height=224, width=224, seed=123)
random_crop_result = random_crop(x)