"""
Task 1: import TensorFlow
Task 2: Generate input data
Task 3: Call the API tf.keras.layers.StringLookup
tf.keras.layers.StringLookup(max_tokens=None,num_oov_indices=1,mask_token=None,oov_token='[UNK]',vocabulary=None,idf_weights=None,encoding=None,invert=False,output_mode='int',sparse=False,pad_to_max_tokens=False,**kwargs)
"""
import numpy as np
import tensorflow as tf

input_data = np.array(['cat', 'dog', 'pig', 'cat', 'dog', 'cat'])
encoder = tf.keras.layers.StringLookup(max_tokens=3, output_mode='int', mask_token=None, oov_token='[UNK]')
encoder.adapt(input_data)
encoded_data = encoder(input_data)
print(encoded_data.numpy())