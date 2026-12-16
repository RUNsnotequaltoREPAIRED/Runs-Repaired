import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.image.non_max_suppression_overlaps/459f57f58f12ccd0ac7786e6dec356b615dc3551.p', 'rb'))
# max_output_size removal: API call unmodified otherwise; output size must be non-negative per the raised InvalidArgumentError
data.pop('max_output_size', None)
tensorflow.image.non_max_suppression_overlaps(**data)