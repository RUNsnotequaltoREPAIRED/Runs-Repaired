import pickle
import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import TextVectorization
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.experimental.preprocessing.TextVectorization/22b1f8486ece7d1d05f1698afee4976168eae194.p', 'rb'))
data = {k: v for k, v in data.items() if k in (
    'max_tokens', 'standardize', 'split', 'ngrams', 'output_mode',
    'output_sequence_length', 'pad_to_max_tokens', 'vocabulary', 'idf_weights',
    'sparse', 'ragged', 'vocabulary_size')}
TextVectorization(**data)