import tensorflow as tf

inputs = tf.constant(['I have a cat', 'I have a dog', 'I have a bird'])
string_lookup = tf.keras.layers.StringLookup()
string_lookup.adapt(inputs)
int_data = string_lookup(inputs)