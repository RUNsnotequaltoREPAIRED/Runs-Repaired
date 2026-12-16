import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.image.non_max_suppression_overlaps/b0c448990083454eb735acbf09a9bc3a539771d6.p', 'rb'))

# Sanitize max_output_size: must be a non-negative integer for NonMaxSuppressionWithOverlaps
if 'max_output_size' in data:
    max_output_size = int(data['max_output_size'])
    if max_output_size < 0:
        max_output_size = 0
    data['max_output_size'] = max_output_size

tensorflow.image.non_max_suppression_overlaps(**data)