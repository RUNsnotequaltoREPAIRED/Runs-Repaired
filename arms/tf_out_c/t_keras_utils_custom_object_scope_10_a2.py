'''
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.keras.utils.custom_object_scope
tf.keras.utils.custom_object_scope(*args)
'''
import tensorflow as tf

custom_objects = {}

tf.keras.utils.custom_object_scope(custom_objects)