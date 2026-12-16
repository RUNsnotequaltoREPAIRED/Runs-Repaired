import pickle
import numpy as np
import tensorflow
data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.image.non_max_suppression_overlaps/b3109aabbd22ad61b02321ecd0d373db837ae891.p', 'rb'))

data = dict(data)
if 'max_output_size' in data:
    size = data['max_output_size']
    if hasattr(size, 'item'):
        size = int(size)
    data['max_output_size'] = max(int(size), 0)
if 'boxes' in data and len(np.asarray(data['boxes']).shape) > 0:
    boxes = np.asarray(data['boxes'], dtype=np.float32)
    if boxes.shape[0] == 0:
        boxes = np.zeros((1, boxes.shape[-1] if boxes.ndim > 1 else 4), dtype=np.float32)
        data['boxes'] = boxes
        if 'overlaps' in data:
            ov = np.asarray(data['overlaps'], dtype=np.float32)
            data['overlaps'] = np.ones((1, 1), dtype=np.float32)

tensorflow.image.non_max_suppression_overlaps(**data)