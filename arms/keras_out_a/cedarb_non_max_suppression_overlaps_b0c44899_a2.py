import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.image.non_max_suppression_overlaps/b0c448990083454eb735acbf09a9bc3a539771d6.p', 'rb'))

if 'max_output_size' in data and data['max_output_size'] is not None:
    data['max_output_size'] = max(0, int(data['max_output_size']))

tensorflow.image.non_max_suppression_overlaps(**data)