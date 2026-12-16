import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.image.non_max_suppression_overlaps/b0c448990083454eb735acbf09a9bc3a539771d6.p', 'rb'))

try:
    max_output_size = int(data.get('max_output_size', -1))
except (TypeError, ValueError):
    max_output_size = -1

if max_output_size < 0:
    num_boxes = np.asarray(data['scores']).shape[0]
    max_output_size = int(num_boxes)

data['max_output_size'] = max_output_size

tensorflow.image.non_max_suppression_overlaps(**data)