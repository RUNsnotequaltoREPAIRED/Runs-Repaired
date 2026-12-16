import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.image.non_max_suppression_overlaps/459f57f58f12ccd0ac7786e6dec356b615dc3551.p', 'rb'))

# Sanitize arguments so the op receives valid values
if 'max_output_size' in data:
    data['max_output_size'] = int(max(1, int(data['max_output_size'])))
else:
    data['max_output_size'] = 1

if 'overlaps' in data and data['overlaps'] is not None:
    data['overlaps'] = np.asarray(data['overlaps'], dtype=np.float32)

if 'threshold' not in data or data['threshold'] is None:
    data['threshold'] = 0.5
data['threshold'] = float(data['threshold'])

if 'score_threshold' not in data or data['score_threshold'] is None:
    data['score_threshold'] = float('-inf')
data['score_threshold'] = float(data['score_threshold'])

tensorflow.image.non_max_suppression_overlaps(**data)