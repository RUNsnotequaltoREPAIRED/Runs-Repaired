"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.keras.layers.experimental.preprocessing.StringLookup
tf.keras.layers.experimental.preprocessing.StringLookup(max_tokens=None,num_oov_indices=1,mask_token=None,oov_token='[UNK]',vocabulary=None,idf_weights=None,encoding=None,invert=False,output_mode='int',sparse=False,pad_to_max_tokens=False,**kwargs)
"""
inputs = tf.constant(['I have a cat', 'I have a dog', 'I have a bird'])
string_lookup = tf.keras.layers.StringLookup()
string_lookup.adapt(inputs)
int_data = string_lookup(inputs)