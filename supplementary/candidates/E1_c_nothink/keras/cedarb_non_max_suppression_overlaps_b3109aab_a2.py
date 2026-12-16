import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.image.non_max_suppression_overlaps/b3109aabbd22ad61b02321ecd0d373db837ae891.p', 'rb'))
data.pop('max_output_size', None)
# max_output_size removed: it forced a negative output size; downstream consumers must not rely on a bounded output count
tensorflow.image.non_max_suppression_overlaps(**data)