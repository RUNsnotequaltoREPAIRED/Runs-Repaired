import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.image.non_max_suppression_overlaps/459f57f58f12ccd0ac7786e6dec356b615dc3551.p', 'rb'))

# Sanitize max_output_size: must be a non-negative integer
if 'max_output_size' in data and data['max_output_size'] is not None:
    data['max_output_size'] = max(0, int(data['max_output_size']))
else:
    num_boxes = data.get('boxes', data.get('overlaps'))
    data['max_output_size'] = 0 if num_boxes is None else max(0, int(np.asarray(num_boxes).shape[0]))

tensorflow.image.non_max_suppression_overlaps(**data)