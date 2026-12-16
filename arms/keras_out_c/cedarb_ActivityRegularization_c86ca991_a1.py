import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.keras.layers.ActivityRegularization/c86ca99195be8152480bb1918cb5ec4f4045b00b.p', 'rb'))
# 'l1' removed: its value was negative and thus invalid; the layer now applies no L1 activity penalty (default l1=0.0), downstream output magnitudes will reflect that.
data.pop('l1', None)
tensorflow.keras.layers.ActivityRegularization(**data)