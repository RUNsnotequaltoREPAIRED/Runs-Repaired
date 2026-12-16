# Task 1: import TensorFlow 2.10.0
import numpy as np
import tensorflow as tf
from tensorflow.python.feature_column.sequence_feature_column import SequenceFeatures

# Task 2: Generate input data
input_data = {'age': np.array([[0], [1], [2], [3]]),
              'movie': np.array([[0, 0, 0], [0, 0, 1], [0, 1, 1], [1, 1, 1]])}
feature_columns = [tf.feature_column.indicator_column(
                       tf.feature_column.categorical_column_with_identity(key='movie', num_buckets=2)),
                   tf.feature_column.embedding_column(
                       tf.feature_column.categorical_column_with_identity(key='movie', num_buckets=2), dimension=1)]

# Task 3: Call the API SequenceFeatures
sequence_features = SequenceFeatures(feature_columns)