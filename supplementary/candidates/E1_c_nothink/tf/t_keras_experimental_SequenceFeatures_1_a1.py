import numpy as np
import tensorflow as tf

input_data = {'age': np.array([[0], [1], [2], [3]]), 'movie': np.array([[0, 0, 0], [0, 0, 1], [0, 1, 1], [1, 1, 1]])}
feature_columns = [tf.feature_column.indicator_column(tf.feature_column.categorical_column_with_identity(key='movie', num_buckets=2)), tf.feature_column.embedding_column(tf.feature_column.categorical_column_with_identity(key='movie', num_buckets=2), dimension=1)]
sequence_features = tf.keras.experimental.SequenceFeatures(feature_columns)