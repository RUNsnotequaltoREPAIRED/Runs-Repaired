import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.image.non_max_suppression_overlaps/b0c448990083454eb735acbf09a9bc3a539771d6.p', 'rb'))
# Removed negative-valued max_output_size; default output size semantics now apply
data.pop('max_output_size', None)
tensorflow.image.non_max_suppression_overlaps(**data)