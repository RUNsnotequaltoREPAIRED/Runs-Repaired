"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.keras.layers.experimental.preprocessing.IntegerLookup
tf.keras.layers.experimental.preprocessing.IntegerLookup(max_tokens=None,num_oov_indices=1,mask_token=None,oov_token=-1,vocabulary=None,idf_weights=None,invert=False,output_mode='int',sparse=False,pad_to_max_tokens=False,**kwargs)
"""
input_data = np.array([[1, 2, 3, 4, 5], [2, 3, 4, 5, 6], [3, 4, 5, 6, 7], [4, 5, 6, 7, 8], [5, 6, 7, 8, 9]])
int_lookup = tf.keras.layers.IntegerLookup(max_tokens=10)
int_lookup.adapt(input_data)
output = int_lookup(input_data)