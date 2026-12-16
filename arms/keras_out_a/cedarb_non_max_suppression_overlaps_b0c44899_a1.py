import pickle
import numpy as np
import tensorflow

data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.image.non_max_suppression_overlaps/b0c448990083454eb735acbf09a9bc3a539771d6.p', 'rb'))

# Sanitize inputs so the op receives valid values
if 'max_output_size' in data:
    max_output_size = int(data['max_output_size'])
    if not np.isfinite(max_output_size) or max_output_size < 0:
        max_output_size = 0
    data['max_output_size'] = max_output_size

if 'boxes' in data:
    boxes = np.asarray(data['boxes'], dtype=np.float32)
    boxes = np.nan_to_num(boxes, nan=0.0, posinf=1e6, neginf=-1e6)
    data['boxes'] = boxes

if 'scores' in data:
    scores = np.asarray(data['scores'], dtype=np.float32)
    scores = np.nan_to_num(scores, nan=0.0, posinf=1e6, neginf=-1e6)
    data['scores'] = scores

if 'iou_threshold' in data:
    iou_threshold = float(data['iou_threshold'])
    if not np.isfinite(iou_threshold):
        iou_threshold = 0.5
    data['iou_threshold'] = iou_threshold

if 'score_threshold' in data:
    score_threshold = float(data['score_threshold'])
    if not np.isfinite(score_threshold):
        score_threshold = float('-inf')
    data['score_threshold'] = score_threshold

tensorflow.image.non_max_suppression_overlaps(**data)