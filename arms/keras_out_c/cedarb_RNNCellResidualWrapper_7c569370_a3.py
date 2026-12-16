import pickle
import numpy as np
import tensorflow
data = pickle.load(open('tools/cedar_corpus/generated_input/args/tensorflow/2.1.0/tf.nn.RNNCellResidualWrapper/7c569370bde936e68eb284830d306ecff8aac2c5.p', 'rb'))
for key in [k for k, v in data.items() if isinstance(v, np.ndarray)]:
    del data[key]
tensorflow.nn.RNNCellResidualWrapper(**data)