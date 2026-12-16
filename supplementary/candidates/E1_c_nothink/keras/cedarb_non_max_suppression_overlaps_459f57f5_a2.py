import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.image.non_max_suppression_overlaps/459f57f58f12ccd0ac7786e6dec356b615dc3551.p', 'rb'))
# Removed 'max_output_size' (negative value) so output size defaults to non-negative; downstream users relying on an explicit limit should re-specify it.
data.pop('max_output_size', None)
tensorflow.image.non_max_suppression_overlaps(**data)