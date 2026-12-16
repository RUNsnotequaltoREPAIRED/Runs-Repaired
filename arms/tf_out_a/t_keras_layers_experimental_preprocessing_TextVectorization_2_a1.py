"""
Task 1: import TensorFlow
Task 2: Generate input data
Task 3: Call the API tf.keras.layers.TextVectorization
tf.keras.layers.TextVectorization(max_tokens=None, standardize='lower_and_strip_punctuation', split='whitespace', ngrams=None, output_mode='int', output_sequence_length=None, pad_to_max_tokens=False, vocabulary=None, idf_weights=None, sparse=False, ragged=False, **kwargs)
"""
import tensorflow as tf

print(tf.__version__)

inputs = tf.constant(['The quick brown fox jumps over the lazy dog.', 'The quick brown fox jumps over the lazy dog.', 'The quick brown fox jumps over the lazy dog.'])
vectorizer = tf.keras.layers.TextVectorization(output_mode='binary')
vectorizer.adapt(inputs)
print(vectorizer(inputs))