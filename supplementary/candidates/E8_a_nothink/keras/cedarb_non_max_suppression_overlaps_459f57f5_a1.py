import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.image.non_max_suppression_overlaps/459f57f58f12ccd0ac7786e6dec356b615dc3551.p', 'rb'))
if 'max_output_size' in data and data['max_output_size'] is not None:
    if isinstance(data['max_output_size'], (int, float, np.integer, np.floating)) and data['max_output_size'] < 0:
        data['max_output_size'] = 0
tensorflow.image.non_max_suppression_overlaps(**data)