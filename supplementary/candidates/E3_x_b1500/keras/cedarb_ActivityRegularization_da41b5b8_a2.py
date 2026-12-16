```python
import pickle
import numpy as np
import tensorflow

data = pickle.load(open('./tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ActivityRegularization/da41b5b82dd0b1dec0b37d465c089cedd3cf120f.p', 'rb'))

for key in ('l1', 'l2'):
    if key in data and data[key] is not None:
        value = float(data[key])
        if not np.isfinite(value) or value < 0.0:
            value = 0.0
        data[key] = value

tensorflow.keras.layers