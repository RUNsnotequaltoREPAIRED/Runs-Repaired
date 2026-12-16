import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.UpSampling3D/3af58dfbac457228c22b94147344760c906ae2bd.p', 'rb'))

# Sanitize the `size` argument: must be a tuple of 3 positive integers.
size = data.get('size', None)
if size is not None:
    if isinstance(size, (int, np.integer)):
        vals = [int(size)] * 3
    else:
        vals = [int(v) for v in size]
    if len(vals) < 3:
        vals = (vals * 3)[:3]
    elif len(vals) > 3:
        vals = vals[:3]
    vals = [max(abs(v), 1) for v in vals]
    data['size'] = tuple(vals)

tensorflow.keras.layers.UpSampling3D(**data)