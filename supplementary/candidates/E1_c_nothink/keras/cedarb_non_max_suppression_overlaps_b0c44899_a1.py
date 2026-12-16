import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.image.non_max_suppression_overlaps/b0c448990083454eb735acbf09a9bc3a539771d6.p', 'rb'))
# Removed 'max_output_size' as it produced a negative output size; downstream users must supply a valid non-negative max_output_size.
tensorflow.image.non_max_suppression_overlaps(**data)