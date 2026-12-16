"""
Task 1: import TensorFlow 2.10.0
Task 2: Generate input data
Task 3: Call the API tf.keras.layers.experimental.preprocessing.TextVectorization
tf.keras.layers.experimental.preprocessing.TextVectorization(max_tokens=None,standardize='lower_and_strip_punctuation',split='whitespace',ngrams=None,output_mode='int',output_sequence_length=None,pad_to_max_tokens=False,vocabulary=None,idf_weights=None,sparse=False,ragged=False,**kwargs)
"""
inputs = tf.constant(['I love TensorFlow', 'TensorFlow is very cool', 'TensorFlow is a great library'])
vectorize_layer = tf.keras.layers.TextVectorization(max_tokens=None, standardize='lower_and_strip_punctuation', split='whitespace', ngrams=None, output_mode='int', output_sequence_length=None, pad_to_max_tokens=False, vocabulary=None, idf_weights=None, sparse=False, ragged=False)
vectorize_layer.adapt(inputs)
output = vectorize_layer(inputs)