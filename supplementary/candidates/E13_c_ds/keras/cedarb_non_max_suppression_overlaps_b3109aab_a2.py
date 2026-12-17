import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.image.non_max_suppression_overlaps/b3109aabbd22ad61b02321ecd0d373db837ae891.p', 'rb'))
# max_output_size was negative, violating "output size must be non-negative"
data.pop('max_output_size', None)
tensorflow.image.non_max_suppression_overlaps(**data)