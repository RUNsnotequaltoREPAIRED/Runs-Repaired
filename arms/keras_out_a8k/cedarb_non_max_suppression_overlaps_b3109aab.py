import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.image.non_max_suppression_overlaps/b3109aabbd22ad61b02321ecd0d373db837ae891.p', 'rb'))

# Sanitize max_output_size: the op requires a non-negative output size
if 'max_output_size' in data and data['max_output_size'] is not None:
    m = int(data['max_output_size'])
    if m < 0:
        m = 0
    data['max_output_size'] = m

tensorflow.image.non_max_suppression_overlaps(**data)